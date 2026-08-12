from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from brie_tokenizer import CharTokenizer
from tiny_model import TinyBrieModel


def normalize_seed(seed: str, tokenizer: CharTokenizer) -> str:
    allowed = set(tokenizer.chars)
    fallback = "\n" if "\n" in allowed else tokenizer.chars[0]
    return "".join(ch if ch in allowed else fallback for ch in seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample text from BRIE v0 tiny.")
    parser.add_argument("--checkpoint", default="checkpoints/brie_tiny.npz")
    parser.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    parser.add_argument("--seed-text", default="User: hello\nBRIE:")
    parser.add_argument("--tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--random-seed", type=int, default=7)
    args = parser.parse_args()

    lab_root = Path(__file__).resolve().parents[1]
    checkpoint_path = (lab_root / args.checkpoint).resolve()
    tokenizer_path = (lab_root / args.tokenizer).resolve()

    tokenizer = CharTokenizer.load(tokenizer_path)
    model = TinyBrieModel.load(checkpoint_path)
    rng = np.random.default_rng(args.random_seed)

    seed_text = normalize_seed(args.seed_text, tokenizer)
    ids = tokenizer.encode(seed_text)
    pad_id = tokenizer.stoi.get("\n", 0)

    while len(ids) < model.config.context_size:
        ids.insert(0, pad_id)

    generated = ids[:]
    for _ in range(args.tokens):
        context = generated[-model.config.context_size :]
        probs = model.predict_next(context, temperature=args.temperature)
        next_id = int(rng.choice(np.arange(tokenizer.vocab_size), p=probs))
        generated.append(next_id)

    print(tokenizer.decode(generated).lstrip())


if __name__ == "__main__":
    main()
