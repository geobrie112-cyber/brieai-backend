from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path


ALLOWED_LICENSES = {
    "owned",
    "user-provided",
    "public-domain",
    "mit",
    "apache-2.0",
    "bsd-2-clause",
    "bsd-3-clause",
    "cc0",
}

SECRET_PATTERNS = [
    re.compile(r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?([A-Za-z0-9_\-]{12,})"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
]
EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_PATTERN = re.compile(r"\+?\d[\d\s().-]{7,}\d")


@dataclass
class DatasetRecord:
    text: str
    source: str
    license: str
    category: str
    language: str
    date_added: str
    checksum: str


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    for pattern in SECRET_PATTERNS:
        text = pattern.sub("[redacted-secret]", text)
    text = EMAIL_PATTERN.sub("[redacted-email]", text)
    text = PHONE_PATTERN.sub("[redacted-phone]", text)
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def checksum(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def detect_language(path: str, text: str) -> str:
    lower = path.lower()
    if lower.endswith(".dart") or "import 'package:flutter" in text:
        return "Dart"
    if lower.endswith(".py"):
        return "Python"
    if lower.endswith(".js"):
        return "JavaScript"
    if lower.endswith(".ts"):
        return "TypeScript"
    if lower.endswith(".json"):
        return "JSON"
    return "English"


def build_records(input_dir: Path, source: str, license_name: str, category: str) -> list[DatasetRecord]:
    normalized_license = license_name.lower()
    if normalized_license not in ALLOWED_LICENSES:
        raise ValueError(f"License {license_name!r} is not approved for BRIE training.")

    records: list[DatasetRecord] = []
    seen: set[str] = set()
    for path in input_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".zip"}:
            continue
        text = clean_text(path.read_text(encoding="utf-8", errors="ignore"))
        if not text:
            continue
        digest = checksum(text)
        if digest in seen:
            continue
        seen.add(digest)
        records.append(
            DatasetRecord(
                text=text,
                source=source,
                license=normalized_license,
                category=category,
                language=detect_language(path.name, text),
                date_added=date.today().isoformat(),
                checksum=digest,
            )
        )
    return records


def write_jsonl(records: list[DatasetRecord], out_dir: Path, validation_ratio: float = 0.1) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    split = max(1, int(len(records) * (1 - validation_ratio)))
    train = records[:split]
    validation = records[split:]
    for name, subset in [("train.jsonl", train), ("validation.jsonl", validation)]:
        with (out_dir / name).open("w", encoding="utf-8") as handle:
            for record in subset:
                handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
    stats = {
        "records": len(records),
        "train": len(train),
        "validation": len(validation),
        "characters": sum(len(record.text) for record in records),
        "categories": sorted({record.category for record in records}),
        "languages": sorted({record.language for record in records}),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare BRIE-owned/licensed JSONL datasets.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--out-dir", default="datasets/processed/debug")
    parser.add_argument("--source", required=True)
    parser.add_argument("--license", required=True)
    parser.add_argument("--category", default="general")
    args = parser.parse_args()

    records = build_records(Path(args.input_dir), args.source, args.license, args.category)
    write_jsonl(records, Path(args.out_dir))
    print(f"wrote {len(records)} records to {args.out_dir}")


if __name__ == "__main__":
    main()
