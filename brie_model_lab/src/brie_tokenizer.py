import json
from pathlib import Path


class CharTokenizer:
    """A tiny character tokenizer owned by BRIE."""

    def __init__(self, chars: list[str]):
        if not chars:
            raise ValueError("Tokenizer needs at least one character.")

        self.chars = chars
        self.stoi = {ch: idx for idx, ch in enumerate(chars)}
        self.itos = {idx: ch for idx, ch in enumerate(chars)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        chars = sorted(set(text))
        return cls(chars)

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        unknown = [ch for ch in text if ch not in self.stoi]
        if unknown:
            preview = "".join(sorted(set(unknown)))[:20]
            raise ValueError(f"Text has characters outside the tokenizer: {preview!r}")
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[int(idx)] for idx in ids)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps({"chars": self.chars}, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(list(data["chars"]))
