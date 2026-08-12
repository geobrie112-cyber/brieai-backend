from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from brie_tokenizer import CharTokenizer
from tiny_model import TinyBrieModel, TinyConfig


def make_batch(
    ids: np.ndarray,
    context_size: int,
    batch_size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    starts = rng.integers(0, len(ids) - context_size - 1, size=batch_size)
    x = np.stack([ids[start : start + context_size] for start in starts])
    y = np.array([ids[start + context_size] for start in starts], dtype=np.int64)
    return x.astype(np.int64), y


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BRIE v0 tiny from scratch.")
    parser.add_argument("--data", default="data/seed.txt")
    parser.add_argument("--checkpoint", default="checkpoints/brie_tiny.npz")
    parser.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--context-size", type=int, default=32)
    parser.add_argument("--embed-size", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    lab_root = Path(__file__).resolve().parents[1]
    data_path = (lab_root / args.data).resolve()
    checkpoint_path = (lab_root / args.checkpoint).resolve()
    tokenizer_path = (lab_root / args.tokenizer).resolve()

    text = data_path.read_text(encoding="utf-8")
    if len(text) < args.context_size + 2:
        raise ValueError("Training text is too short for the selected context size.")

    tokenizer = CharTokenizer.from_text(text)
    ids = np.array(tokenizer.encode(text), dtype=np.int64)
    rng = np.random.default_rng(args.seed)

    model = TinyBrieModel(
        TinyConfig(
            vocab_size=tokenizer.vocab_size,
            context_size=args.context_size,
            embed_size=args.embed_size,
            hidden_size=args.hidden_size,
            seed=args.seed,
        )
    )

    print("BRIE tiny training started")
    print(f"characters: {len(text)}")
    print(f"vocab size: {tokenizer.vocab_size}")
    print(f"context size: {args.context_size}")

    last_loss = None
    for step in range(1, args.steps + 1):
        x, y = make_batch(ids, args.context_size, args.batch_size, rng)
        loss, grads = model.loss_and_grads(x, y)
        model.step_adam(grads, learning_rate=args.learning_rate)
        last_loss = loss

        if step == 1 or step % 100 == 0 or step == args.steps:
            print(f"step {step:>5}/{args.steps} loss {loss:.4f}")

    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(tokenizer_path)
    model.save(checkpoint_path)
    print(f"saved tokenizer: {tokenizer_path}")
    print(f"saved checkpoint: {checkpoint_path}")
    print(f"final loss: {last_loss:.4f}")


if __name__ == "__main__":
    main()
