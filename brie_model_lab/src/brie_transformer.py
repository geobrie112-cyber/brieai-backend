from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class BrieTransformerConfig:
    name: str
    vocab_size: int
    context_length: int
    embedding_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    ffn_size: int
    moe_top_k: int = 8
    num_experts: int = 64
    num_shared_experts: int = 2
    dropout: float = 0.0
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    sliding_window: int | None = None
    seed: int = 42


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def precompute_freqs_cis(dim: int, max_seq_len: int, theta: float = 10000.0) -> torch.Tensor:
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(max_seq_len).float()
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    freqs_cis = freqs_cis[:x.shape[1]].unsqueeze(0)
    x_rot = torch.view_as_real(x_complex * freqs_cis).flatten(-2)
    return x_rot.type_as(x)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, ffn_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w1 = nn.Linear(dim, ffn_dim, bias=False)
        self.w2 = nn.Linear(ffn_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, ffn_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class MultiHeadLatentAttention(nn.Module):
    def __init__(self, config: BrieTransformerConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.embedding_size // config.num_heads
        self.kv_dim = config.num_kv_heads * self.head_dim

        self.wq = nn.Linear(config.embedding_size, config.num_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(config.embedding_size, self.kv_dim, bias=False)
        self.wv = nn.Linear(config.embedding_size, self.kv_dim, bias=False)
        self.wo = nn.Linear(config.num_heads * self.head_dim, config.embedding_size, bias=False)

        self.qk_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attn_dropout = nn.Dropout(config.dropout)

        self.wkv_b = nn.Linear(
            self.num_kv_heads * self.head_dim * 2,
            self.num_heads * self.head_dim,
            bias=False,
        )

        mask = torch.tril(torch.ones(config.context_length, config.context_length))
        self.register_buffer(
            "causal_mask",
            mask.view(1, 1, config.context_length, config.context_length),
        )
        self.scale = self.head_dim ** -0.5

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        batch, tokens, _ = x.shape

        q = self.wq(x).view(batch, tokens, self.num_heads, self.head_dim)
        k = self.wk(x).view(batch, tokens, self.num_kv_heads, self.head_dim)
        v = self.wv(x).view(batch, tokens, self.num_kv_heads, self.head_dim)

        q = apply_rotary_emb(q, freqs_cis)
        k = apply_rotary_emb(k, freqs_cis)

        q = self.qk_norm(q)
        k = self.qk_norm(k)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if kv_cache is not None:
            k_cache, v_cache = kv_cache
            k = torch.cat([k_cache, k], dim=2)
            v = torch.cat([v_cache, v], dim=2)

        new_kv_cache = (k, v)

        k = k.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
        v = v.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)

        scores = (q @ k.transpose(-2, -1)) * self.scale
        scores = scores.masked_fill(
            self.causal_mask[:, :, :tokens, :tokens] == 0, float("-inf")
        )
        weights = F.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)

        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(batch, tokens, -1)
        return self.wo(out), new_kv_cache


class DeepSeekMoE(nn.Module):
    def __init__(self, config: BrieTransformerConfig) -> None:
        super().__init__()
        self.num_experts = config.num_experts
        self.num_shared_experts = config.num_shared_experts
        self.moe_top_k = config.moe_top_k
        self.expert_size = config.ffn_size // config.num_experts

        self.gate = nn.Linear(config.embedding_size, config.num_experts, bias=False)

        self.experts = nn.ModuleList([
            SwiGLU(config.embedding_size, self.expert_size, config.dropout)
            for _ in range(config.num_experts)
        ])

        self.shared_experts = nn.ModuleList([
            SwiGLU(config.embedding_size, self.expert_size, config.dropout)
            for _ in range(config.num_shared_experts)
        ])

        self.norm = RMSNorm(config.embedding_size, eps=config.rms_norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, dim = x.shape
        x_flat = x.view(-1, dim)

        gate_logits = self.gate(x_flat)
        gate_weights = F.softmax(gate_logits, dim=-1)
        top_k_weights, top_k_indices = torch.topk(gate_weights, self.moe_top_k, dim=-1)
        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)

        shared_output = torch.zeros_like(x_flat)
        for expert in self.shared_experts:
            shared_output = shared_output + expert(x_flat) / self.num_shared_experts

        expert_output = torch.zeros_like(x_flat)
        for k_idx in range(self.moe_top_k):
            expert_idx = top_k_indices[:, k_idx]
            weight = top_k_weights[:, k_idx].unsqueeze(-1)
            for e in range(self.num_experts):
                mask = expert_idx == e
                if mask.any():
                    expert_input = x_flat[mask]
                    expert_output[mask] = expert_output[mask] + weight[mask] * self.experts[e](expert_input)

        return self.norm(shared_output + expert_output.view(batch, tokens, dim))


class TransformerBlock(nn.Module):
    def __init__(self, config: BrieTransformerConfig, layer_idx: int) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.embedding_size, eps=config.rms_norm_eps)
        self.attn = MultiHeadLatentAttention(config)
        self.ffn_norm = RMSNorm(config.embedding_size, eps=config.rms_norm_eps)
        self.ffn = DeepSeekMoE(config)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attn_out, new_kv_cache = self.attn(self.attn_norm(x), freqs_cis, kv_cache)
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_kv_cache


class BrieDecoderOnlyTransformer(nn.Module):
    def __init__(self, config: BrieTransformerConfig) -> None:
        super().__init__()
        self.config = config
        torch.manual_seed(config.seed)

        self.token_embedding = nn.Embedding(config.vocab_size, config.embedding_size)
        self.dropout = nn.Dropout(config.dropout)

        self.layers = nn.ModuleList([
            TransformerBlock(config, i) for i in range(config.num_layers)
        ])

        self.norm = RMSNorm(config.embedding_size, eps=config.rms_norm_eps)
        self.head = nn.Linear(config.embedding_size, config.vocab_size, bias=False)

        self.freqs_cis = precompute_freqs_cis(
            config.embedding_size // config.num_heads,
            config.context_length * 2,
            config.rope_theta,
        )

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[tuple[torch.Tensor, torch.Tensor]]]:
        batch, tokens = input_ids.shape
        if tokens + start_pos > self.config.context_length:
            raise ValueError("input exceeds context_length")

        freqs_cis = self.freqs_cis[start_pos:start_pos + tokens].to(input_ids.device)

        x = self.token_embedding(input_ids)
        x = self.dropout(x)

        new_kv_caches = []
        for i, layer in enumerate(self.layers):
            cache = kv_caches[i] if kv_caches is not None else None
            x, new_cache = layer(x, freqs_cis, cache)
            new_kv_caches.append(new_cache)

        logits = self.head(self.norm(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss, new_kv_caches

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        top_k: int | None = 50,
        top_p: float = 0.95,
        repetition_penalty: float = 1.05,
        eos_id: int | None = None,
    ) -> torch.Tensor:
        self.eval()
        kv_caches = None
        generated = input_ids

        logits, _, kv_caches = self(generated, start_pos=0)
        next_logits = logits[:, -1, :] / max(temperature, 1e-6)

        if repetition_penalty != 1.0:
            for token_id in set(generated[0].tolist()):
                next_logits[:, token_id] /= repetition_penalty

        next_logits = apply_top_k_top_p(next_logits, top_k=top_k, top_p=top_p)
        probs = F.softmax(next_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        generated = torch.cat([generated, next_id], dim=1)

        if eos_id is not None and int(next_id.item()) == eos_id:
            return generated

        for pos in range(1, max_new_tokens):
            logits, _, kv_caches = self(
                next_id, kv_caches=kv_caches, start_pos=generated.shape[1] - 1
            )
            next_logits = logits[:, -1, :] / max(temperature, 1e-6)

            if repetition_penalty != 1.0:
                for token_id in set(generated[0].tolist()):
                    next_logits[:, token_id] /= repetition_penalty

            next_logits = apply_top_k_top_p(next_logits, top_k=top_k, top_p=top_p)
            probs = F.softmax(next_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_id], dim=1)

            if eos_id is not None and int(next_id.item()) == eos_id:
                break

        return generated

    def save_checkpoint(
        self,
        path: str | Path,
        optimizer: torch.optim.Optimizer | None = None,
        step: int = 0,
        best_val_loss: float = float("inf"),
    ) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "config": asdict(self.config),
            "model": self.state_dict(),
            "step": step,
            "best_val_loss": best_val_loss,
        }
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(
        cls, path: str | Path, map_location: str = "cpu"
    ) -> "BrieDecoderOnlyTransformer":
        payload = torch.load(path, map_location=map_location)
        model = cls(BrieTransformerConfig(**payload["config"]))
        model.load_state_dict(payload["model"])
        return model


def apply_top_k_top_p(
    logits: torch.Tensor,
    top_k: int | None = None,
    top_p: float = 1.0,
) -> torch.Tensor:
    filtered = logits.clone()
    if top_k is not None and top_k > 0:
        values, _ = torch.topk(filtered, min(top_k, filtered.size(-1)))
        cutoff = values[:, -1].unsqueeze(-1)
        filtered = filtered.masked_fill(filtered < cutoff, float("-inf"))

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(filtered, descending=True)
        cumulative = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_mask = cumulative > top_p
        sorted_mask[:, 1:] = sorted_mask[:, :-1].clone()
        sorted_mask[:, 0] = False
        indices_to_remove = sorted_mask.scatter(1, sorted_indices, sorted_mask)
        filtered = filtered.masked_fill(indices_to_remove, float("-inf"))
    return filtered
