from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


SPECIAL_TOKENS = [
    "<pad>", "<unk>", "<bos>", "<eos>", "<sep>",
    "<|thinking|>", "<|code|>", "<|math|>", "<|tool|>",
]

CODE_KEYWORDS = [
    "def", "class", "import", "from", "return", "if", "else", "elif",
    "for", "while", "try", "except", "finally", "with", "as", "yield",
    "lambda", "async", "await", "self", "None", "True", "False",
    "pub", "fn", "let", "mut", "struct", "enum", "impl", "trait",
    "var", "val", "fun", "object", "interface", "type", "const",
    "function", "const", "let", "var", "new", "this", "class",
    "extends", "implements", "export", "default", "static",
    "void", "int", "float", "double", "string", "bool",
]


@dataclass(frozen=True)
class EncodedText:
    ids: list[int]


class BrieBPETokenizer:
    def __init__(
        self,
        vocab: dict[str, int],
        merges: list[tuple[str, str]],
        special_tokens: list[str] | None = None,
    ) -> None:
        self.special_tokens = special_tokens or SPECIAL_TOKENS
        self.vocab = vocab
        self.id_to_token = {idx: token for token, idx in vocab.items()}
        self.merges = merges
        self.merge_ranks = {pair: rank for rank, pair in enumerate(merges)}
        self.unk_id = self.vocab["<unk>"]
        self.bos_id = self.vocab["<bos>"]
        self.eos_id = self.vocab["<eos>"]
        self.pad_id = self.vocab["<pad>"]

    @classmethod
    def train(cls, texts: list[str], vocab_size: int = 32000) -> "BrieBPETokenizer":
        if vocab_size < len(SPECIAL_TOKENS) + 64:
            raise ValueError("vocab_size is too small for BRIE BPE.")

        word_freqs: Counter[tuple[str, ...]] = Counter()
        for text in texts:
            for token in cls._tokenize_text(text):
                pieces = tuple(list(token) + ["</w>"])
                word_freqs[pieces] += 1

        base_chars = sorted({piece for word in word_freqs for piece in word})
        vocab_tokens = list(SPECIAL_TOKENS) + base_chars
        merges: list[tuple[str, str]] = []

        while len(vocab_tokens) < vocab_size:
            pair_counts: Counter[tuple[str, str]] = Counter()
            for pieces, count in word_freqs.items():
                for pair in zip(pieces, pieces[1:]):
                    pair_counts[pair] += count
            if not pair_counts:
                break

            best_pair, best_count = pair_counts.most_common(1)[0]
            if best_count < 2:
                break

            merged = "".join(best_pair)
            merges.append(best_pair)
            vocab_tokens.append(merged)
            word_freqs = Counter({
                cls._merge_word(pieces, best_pair, merged): count
                for pieces, count in word_freqs.items()
            })

        for kw in CODE_KEYWORDS:
            if kw not in vocab_tokens:
                vocab_tokens.append(kw)

        vocab = {token: idx for idx, token in enumerate(vocab_tokens)}
        return cls(vocab=vocab, merges=merges)

    @staticmethod
    def _tokenize_text(text: str) -> list[str]:
        tokens = []
        for segment in re.split(r'(\s+)', text):
            if not segment:
                continue
            if segment.isspace():
                tokens.append(segment)
                continue
            code_pattern = re.compile(
                r'([a-zA-Z_]\w*|[0-9]+\.?[0-9]*|[^\w\s]|\S)'
            )
            for match in code_pattern.finditer(segment):
                tokens.append(match.group(1))
        return tokens

    @staticmethod
    def _merge_word(
        pieces: tuple[str, ...],
        pair: tuple[str, str],
        merged: str,
    ) -> tuple[str, ...]:
        output: list[str] = []
        index = 0
        while index < len(pieces):
            if index < len(pieces) - 1 and (pieces[index], pieces[index + 1]) == pair:
                output.append(merged)
                index += 2
            else:
                output.append(pieces[index])
                index += 1
        return tuple(output)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids: list[int] = []
        if add_special_tokens:
            ids.append(self.bos_id)
        for token in self._tokenize_text(text):
            for piece in self._encode_token(token):
                ids.append(self.vocab.get(piece, self.unk_id))
        if add_special_tokens:
            ids.append(self.eos_id)
        return ids

    def _encode_token(self, token: str) -> list[str]:
        pieces = list(token) + ["</w>"]
        while len(pieces) > 1:
            pairs = list(zip(pieces, pieces[1:]))
            ranked = [
                (self.merge_ranks[pair], pair)
                for pair in pairs
                if pair in self.merge_ranks
            ]
            if not ranked:
                break
            _, best_pair = min(ranked)
            pieces = list(self._merge_word(tuple(pieces), best_pair, "".join(best_pair)))
        return pieces

    def decode(self, ids: list[int]) -> str:
        tokens = [
            self.id_to_token.get(int(idx), "<unk>")
            for idx in ids
            if int(idx) not in {self.pad_id, self.bos_id, self.eos_id}
        ]
        text = "".join(tokens).replace("</w>", " ")
        return " ".join(text.split())

    def save(self, path: str | Path) -> None:
        data = {
            "special_tokens": self.special_tokens,
            "vocab": self.vocab,
            "merges": self.merges,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BrieBPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        merges = [tuple(pair) for pair in data["merges"]]
        return cls(
            vocab={token: int(idx) for token, idx in data["vocab"].items()},
            merges=merges,
            special_tokens=list(data.get("special_tokens", SPECIAL_TOKENS)),
        )
