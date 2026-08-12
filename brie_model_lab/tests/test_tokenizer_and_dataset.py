from __future__ import annotations

from pathlib import Path

from src.brie_bpe_tokenizer import BrieBPETokenizer
from src.dataset_pipeline import build_records, clean_text


def test_bpe_tokenizer_round_trip(tmp_path: Path) -> None:
    tokenizer = BrieBPETokenizer.train(
        ["BRIE explains Dart code. BRIE fixes bugs."],
        vocab_size=128,
    )
    encoded = tokenizer.encode("BRIE fixes bugs")
    decoded = tokenizer.decode(encoded)
    assert "BRIE" in decoded
    assert "fixes" in decoded

    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    loaded = BrieBPETokenizer.load(path)
    assert loaded.decode(loaded.encode("BRIE fixes bugs")) == decoded


def test_dataset_pipeline_redacts_and_tracks_provenance(tmp_path: Path) -> None:
    source_dir = tmp_path / "raw"
    source_dir.mkdir()
    (source_dir / "sample.py").write_text(
        "API_KEY='abc123456789SECRET'\nemail me at test@example.com\nprint('hello')",
        encoding="utf-8",
    )

    records = build_records(source_dir, "unit-test", "owned", "code")
    assert len(records) == 1
    assert "[redacted-secret]" in records[0].text
    assert "[redacted-email]" in records[0].text
    assert records[0].source == "unit-test"
    assert records[0].license == "owned"
    assert records[0].checksum


def test_clean_text_redacts_phone() -> None:
    cleaned = clean_text("Call +260 977 123 456 for help")
    assert "[redacted-phone]" in cleaned
