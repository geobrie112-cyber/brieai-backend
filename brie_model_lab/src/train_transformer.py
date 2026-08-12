from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import torch
import torch.distributed as dist
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP

from brie_bpe_tokenizer import BrieBPETokenizer
from brie_transformer import BrieDecoderOnlyTransformer, BrieTransformerConfig


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def make_batch(ids: torch.Tensor, context_length: int, batch_size: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(0, len(ids) - context_length - 1, (batch_size,))
    x = torch.stack([ids[start: start + context_length] for start in starts]).to(device)
    y = torch.stack([ids[start + 1: start + context_length + 1] for start in starts]).to(device)
    return x, y


@dataclass
class LRSchedule:
    warmup_steps: int = 0
    max_lr: float = 0.0003
    min_lr: float = 0.00003
    decay_steps: int = 100000

    def get_lr(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.max_lr * (step / max(1, self.warmup_steps))
        progress = min(1.0, (step - self.warmup_steps) / max(1, self.decay_steps - self.warmup_steps))
        return self.min_lr + 0.5 * (self.max_lr - self.min_lr) * (1.0 + math.cos(math.pi * progress))


@dataclass
class TrainingMetrics:
    step: int = 0
    train_loss: float = 0.0
    val_loss: float = 0.0
    train_perplexity: float = 0.0
    val_perplexity: float = 0.0
    learning_rate: float = 0.0
    tokens_per_second: float = 0.0
    elapsed_seconds: float = 0.0
    best_val_loss: float = float("inf")
    best_val_perplexity: float = float("inf")
    gpu_memory_gb: float = 0.0
    num_params: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BenchmarkResult:
    prompt: str
    expected_keywords: list[str]
    generated: str
    keyword_hits: int = 0
    total_keywords: int = 0
    score: float = 0.0

    def evaluate(self) -> None:
        generated_lower = self.generated.lower()
        self.keyword_hits = sum(1 for kw in self.expected_keywords if kw.lower() in generated_lower)
        self.total_keywords = len(self.expected_keywords)
        self.score = self.keyword_hits / max(1, self.total_keywords)


BENCHMARKS = [
    BenchmarkResult(
        prompt="<|thinking|>User: What is 2+2?\nBRIE:",
        expected_keywords=["4", "four", "answer"],
        generated="",
    ),
    BenchmarkResult(
        prompt="<|thinking|>User: hello\nBRIE:",
        expected_keywords=["hello", "hi", "hey", "help"],
        generated="",
    ),
    BenchmarkResult(
        prompt="<|thinking|>User: What is Flutter?\nBRIE:",
        expected_keywords=["flutter", "dart", "mobile", "app", "google", "ui"],
        generated="",
    ),
    BenchmarkResult(
        prompt="<|thinking|>User: explain recursion\nBRIE:",
        expected_keywords=["function", "call", "itself", "base case", "recursive"],
        generated="",
    ),
    BenchmarkResult(
        prompt="<|code|>User: write a python hello world\nBRIE:",
        expected_keywords=["print", "hello", "def", "python"],
        generated="",
    ),
    BenchmarkResult(
        prompt="<|thinking|>User: what is machine learning?\nBRIE:",
        expected_keywords=["data", "model", "train", "pattern", "learning", "algorithm"],
        generated="",
    ),
    BenchmarkResult(
        prompt="<|thinking|>User: solve x + 5 = 10\nBRIE:",
        expected_keywords=["5", "subtract", "x = 5"],
        generated="",
    ),
    BenchmarkResult(
        prompt="<|thinking|>User: explain photosynthesis\nBRIE:",
        expected_keywords=["sun", "light", "plant", "chlorophyll", "energy", "co2"],
        generated="",
    ),
]


@torch.no_grad()
def compute_perplexity(model: BrieDecoderOnlyTransformer, ids: torch.Tensor, context_length: int, batch_size: int, device: str) -> float:
    model.eval()
    total_loss = 0.0
    num_batches = 0
    for _ in range(min(50, max(1, len(ids) // (context_length * batch_size)))):
        x, y = make_batch(ids, context_length, batch_size, device)
        _, loss, _ = model(x, y)
        if loss is not None:
            total_loss += float(loss.detach().cpu())
            num_batches += 1
    avg_loss = total_loss / max(1, num_batches)
    return math.exp(min(avg_loss, 20))


@torch.no_grad()
def run_benchmarks(model: BrieDecoderOnlyTransformer, tokenizer: BrieBPETokenizer, device: str) -> list[BenchmarkResult]:
    model.eval()
    results = []
    for bench in BENCHMARKS:
        input_ids = torch.tensor([tokenizer.encode(bench.prompt)], dtype=torch.long, device=device)
        output = model.generate(
            input_ids,
            max_new_tokens=80,
            temperature=0.7,
            top_k=40,
            top_p=0.9,
            eos_id=tokenizer.eos_id,
        )
        generated = tokenizer.decode(output[0].detach().cpu().tolist())
        bench.generated = generated
        bench.evaluate()
        results.append(bench)
    return results


def count_parameters(model: BrieDecoderOnlyTransformer) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_gpu_memory_gb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 ** 3)
    return 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BRIE DeepSeek-level transformer.")
    parser.add_argument("--config", default="configs/brie_debug.json")
    parser.add_argument("--data", default="data/seed.txt")
    parser.add_argument("--out", default="training_runs/brie_debug")
    parser.add_argument("--resume", default="")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    lab_root = Path(__file__).resolve().parents[1]
    config_data = load_config(lab_root / args.config)
    random.seed(config_data["seed"])
    torch.manual_seed(config_data["seed"])

    distributed = "RANK" in os.environ
    if distributed:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        device = f"cuda:{rank}"
        torch.cuda.set_device(device)
    else:
        rank = 0
        world_size = 1
        device = "cuda" if torch.cuda.is_available() else "cpu"

    text = (lab_root / args.data).read_text(encoding="utf-8")
    split = max(1, int(len(text) * 0.9))
    train_text, val_text = text[:split], text[split:]

    out_dir = lab_root / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_path = out_dir / "tokenizer.json"
    checkpoint_path = out_dir / "checkpoint.pt"
    metrics_path = out_dir / "metrics.jsonl"
    benchmark_path = out_dir / "benchmarks.jsonl"

    tokenizer = BrieBPETokenizer.train([train_text], vocab_size=config_data["vocab_size"])
    if rank == 0:
        tokenizer.save(tokenizer_path)

    config = BrieTransformerConfig(
        name=config_data["name"],
        vocab_size=tokenizer.vocab_size,
        context_length=config_data["context_length"],
        embedding_size=config_data["embedding_size"],
        num_layers=config_data["num_layers"],
        num_heads=config_data["num_heads"],
        num_kv_heads=config_data.get("num_kv_heads", config_data["num_heads"] // 4),
        ffn_size=config_data["ffn_size"],
        moe_top_k=config_data.get("moe_top_k", 8),
        num_experts=config_data.get("num_experts", 64),
        num_shared_experts=config_data.get("num_shared_experts", 2),
        dropout=config_data["dropout"],
        rope_theta=config_data.get("rope_theta", 10000.0),
        rms_norm_eps=config_data.get("rms_norm_eps", 1e-6),
        sliding_window=config_data.get("sliding_window"),
        seed=config_data["seed"],
    )

    model = BrieDecoderOnlyTransformer(config).to(device)

    if args.gradient_checkpointing:
        for layer in model.layers:
            layer.gradient_checkpointing = True

    if args.compile:
        model = torch.compile(model)

    if distributed:
        model = DDP(model, device_ids=[rank])

    num_params = count_parameters(model if not distributed else model.module)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config_data["learning_rate"],
        weight_decay=config_data.get("weight_decay", 0.01),
        betas=(config_data.get("beta1", 0.9), config_data.get("beta2", 0.95)),
    )
    start_step = 0
    best_val_loss = float("inf")

    warmup_steps = int(config_data.get("warmup_steps", 0))
    lr_schedule = LRSchedule(
        warmup_steps=warmup_steps,
        max_lr=config_data["learning_rate"],
        min_lr=config_data.get("min_lr", config_data["learning_rate"] * 0.1),
        decay_steps=int(config_data["max_steps"]),
    )

    if args.resume:
        payload = torch.load(lab_root / args.resume, map_location=device)
        model_to_load = model.module if distributed else model
        model_to_load.load_state_dict(payload["model"])
        if "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        start_step = int(payload.get("step", 0))
        best_val_loss = float(payload.get("best_val_loss", float("inf")))

    train_ids = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
    val_ids = torch.tensor(tokenizer.encode(val_text or train_text), dtype=torch.long)
    scaler = GradScaler(enabled=device != "cpu")
    accumulation = int(config_data["gradient_accumulation_steps"])

    if rank == 0:
        print(f"BRIE DeepSeek-level training: {config.name}")
        print(f"device: {device}")
        print(f"parameters: {num_params:,}")
        print(f"vocab size: {tokenizer.vocab_size}")
        print(f"context length: {config.context_length}")
        print(f"layers: {config.num_layers}")
        print(f"heads: {config.num_heads} (kv: {config.num_kv_heads})")
        print(f"experts: {config.num_experts} (top_k: {config.moe_top_k})")
        print(f"warmup steps: {warmup_steps}")
        print(f"max steps: {config_data['max_steps']}")
        print(f"gradient checkpointing: {args.gradient_checkpointing}")

    training_start = time.time()

    for step in range(start_step + 1, int(config_data["max_steps"]) + 1):
        current_lr = lr_schedule.get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = current_lr

        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        tokens_processed = 0
        step_start = time.time()

        for _ in range(accumulation):
            x, y = make_batch(train_ids, config.context_length, int(config_data["batch_size"]), device)
            tokens_processed += x.numel()
            with autocast(enabled=device != "cpu"):
                _, loss, _ = model(x, y)
                assert loss is not None
                loss = loss / accumulation
            scaler.scale(loss).backward()
            total_loss += float(loss.detach().cpu())

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config_data.get("max_grad_norm", 1.0))
        scaler.step(optimizer)
        scaler.update()

        step_elapsed = time.time() - step_start
        tokens_per_sec = tokens_processed / max(0.001, step_elapsed)

        if rank == 0 and (step == 1 or step % 10 == 0 or step == int(config_data["max_steps"])):
            model_to_eval = model.module if distributed else model
            val_loss = evaluate(model_to_eval, val_ids, config.context_length, int(config_data["batch_size"]), device)
            train_ppl = math.exp(min(total_loss, 20))
            val_ppl = math.exp(min(val_loss, 20))
            gpu_mem = get_gpu_memory_gb()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                model_to_eval.save_checkpoint(checkpoint_path, optimizer=optimizer, step=step, best_val_loss=best_val_loss)

            elapsed = time.time() - training_start
            metrics = TrainingMetrics(
                step=step,
                train_loss=total_loss,
                val_loss=val_loss,
                train_perplexity=train_ppl,
                val_perplexity=val_ppl,
                learning_rate=current_lr,
                tokens_per_second=tokens_per_sec,
                elapsed_seconds=elapsed,
                best_val_loss=best_val_loss,
                best_val_perplexity=math.exp(min(best_val_loss, 20)),
                gpu_memory_gb=gpu_mem,
                num_params=num_params,
            )

            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(metrics.to_dict()) + "\n")

            print(
                f"step {step:>6} | "
                f"train_loss {total_loss:.4f} | val_loss {val_loss:.4f} | "
                f"train_ppl {train_ppl:.2f} | val_ppl {val_ppl:.2f} | "
                f"lr {current_lr:.6f} | "
                f"tok/s {tokens_per_sec:.0f} | "
                f"gpu {gpu_mem:.1f}GB | "
                f"elapsed {elapsed:.0f}s"
            )

            sample = sample_text(model_to_eval, tokenizer, "<|thinking|>User: hello\nBRIE:", device)
            print(f"sample: {sample}")

            if step % 100 == 0 or step == int(config_data["max_steps"]):
                benchmarks = run_benchmarks(model_to_eval, tokenizer, device)
                avg_score = sum(b.score for b in benchmarks) / max(1, len(benchmarks))
                with benchmark_path.open("a", encoding="utf-8") as f:
                    for b in benchmarks:
                        f.write(json.dumps({
                            "step": step,
                            "prompt": b.prompt,
                            "score": b.score,
                            "hits": b.keyword_hits,
                            "total": b.total_keywords,
                            "generated": b.generated[:300],
                        }) + "\n")
                print(f"  benchmark avg score: {avg_score:.2%}")

    if distributed:
        dist.destroy_process_group()

    if rank == 0:
        print(f"\ntraining complete. best val_loss: {best_val_loss:.4f}")
        print(f"saved tokenizer: {tokenizer_path}")
        print(f"saved checkpoint: {checkpoint_path}")
        print(f"saved metrics: {metrics_path}")
        print(f"saved benchmarks: {benchmark_path}")


@torch.no_grad()
def evaluate(model: BrieDecoderOnlyTransformer, ids: torch.Tensor, context_length: int, batch_size: int, device: str) -> float:
    model.eval()
    x, y = make_batch(ids, context_length, batch_size, device)
    _, loss, _ = model(x, y)
    assert loss is not None
    return float(loss.detach().cpu())


@torch.no_grad()
def sample_text(model: BrieDecoderOnlyTransformer, tokenizer: BrieBPETokenizer, prompt: str, device: str) -> str:
    input_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    output = model.generate(
        input_ids,
        max_new_tokens=60,
        temperature=0.8,
        top_k=40,
        top_p=0.95,
        eos_id=tokenizer.eos_id,
    )
    return tokenizer.decode(output[0].detach().cpu().tolist())


if __name__ == "__main__":
    import os
    main()
