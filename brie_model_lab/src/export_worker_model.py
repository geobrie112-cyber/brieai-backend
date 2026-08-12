from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np


def encode_tensor(array: np.ndarray) -> dict[str, object]:
    tensor = np.ascontiguousarray(array.astype("<f4"))
    return {
        "shape": list(tensor.shape),
        "dtype": "float32",
        "data": base64.b64encode(tensor.tobytes()).decode("ascii"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export BRIE tiny checkpoint for Cloudflare Workers.")
    parser.add_argument("--checkpoint", default="checkpoints/brie_tiny.npz")
    parser.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    parser.add_argument("--output", default="cloudflare_worker/src/model_data.js")
    args = parser.parse_args()

    lab_root = Path(__file__).resolve().parents[1]
    checkpoint_path = (lab_root / args.checkpoint).resolve()
    tokenizer_path = (lab_root / args.tokenizer).resolve()
    output_path = (lab_root / args.output).resolve()

    checkpoint = np.load(checkpoint_path)
    tokenizer = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    vocab_size, context_size, embed_size, hidden_size, seed = checkpoint["config"].tolist()

    payload = {
        "name": "brie-tiny-v0",
        "source": "BRIE from-scratch NumPy checkpoint",
        "config": {
            "vocabSize": int(vocab_size),
            "contextSize": int(context_size),
            "embedSize": int(embed_size),
            "hiddenSize": int(hidden_size),
            "seed": int(seed),
        },
        "tokenizer": {"chars": tokenizer["chars"]},
        "tensors": {
            "embedding": encode_tensor(checkpoint["embedding"]),
            "w1": encode_tensor(checkpoint["w1"]),
            "b1": encode_tensor(checkpoint["b1"]),
            "w2": encode_tensor(checkpoint["w2"]),
            "b2": encode_tensor(checkpoint["b2"]),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "export const MODEL_DATA = "
        + json.dumps(payload, separators=(",", ":"))
        + ";\n",
        encoding="utf-8",
    )

    print(f"exported: {output_path}")
    print(f"model module bytes: {output_path.stat().st_size}")


if __name__ == "__main__":
    main()
