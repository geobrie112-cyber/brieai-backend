from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_pairs(text: str) -> list[dict[str, str]]:
    pairs = []
    for block in text.strip().split("\n\n"):
        if not block.startswith("User: "):
            continue

        user_marker = "User: "
        brie_marker = "\nBRIE: "
        if brie_marker not in block:
            continue

        user, reply = block.split(brie_marker, 1)
        pairs.append(
            {
                "prompt": user.removeprefix(user_marker).strip(),
                "reply": reply.strip(),
            }
        )

    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Export BRIE seed pairs for Worker English replies.")
    parser.add_argument("--data", default="data/seed.txt")
    parser.add_argument("--output", default="cloudflare_worker/src/response_memory.js")
    args = parser.parse_args()

    lab_root = Path(__file__).resolve().parents[1]
    data_path = (lab_root / args.data).resolve()
    output_path = (lab_root / args.output).resolve()
    pairs = parse_pairs(data_path.read_text(encoding="utf-8"))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "export const RESPONSE_MEMORY = "
        + json.dumps(pairs, indent=2)
        + ";\n",
        encoding="utf-8",
    )

    print(f"exported {len(pairs)} response pairs: {output_path}")


if __name__ == "__main__":
    main()
