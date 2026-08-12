from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class TinyConfig:
    vocab_size: int
    context_size: int = 32
    embed_size: int = 32
    hidden_size: int = 128
    seed: int = 42


class TinyBrieModel:
    """Small char-level language model with manual NumPy backprop."""

    def __init__(self, config: TinyConfig):
        self.config = config
        rng = np.random.default_rng(config.seed)
        scale = 0.02

        self.params = {
            "embedding": rng.normal(0.0, scale, (config.vocab_size, config.embed_size)),
            "w1": rng.normal(
                0.0,
                scale,
                (config.context_size * config.embed_size, config.hidden_size),
            ),
            "b1": np.zeros((config.hidden_size,), dtype=np.float64),
            "w2": rng.normal(0.0, scale, (config.hidden_size, config.vocab_size)),
            "b2": np.zeros((config.vocab_size,), dtype=np.float64),
        }
        self._adam_m = {name: np.zeros_like(value) for name, value in self.params.items()}
        self._adam_v = {name: np.zeros_like(value) for name, value in self.params.items()}
        self._adam_step = 0

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        emb = self.params["embedding"][x]
        flat = emb.reshape(x.shape[0], -1)
        hidden_pre = flat @ self.params["w1"] + self.params["b1"]
        hidden = np.tanh(hidden_pre)
        logits = hidden @ self.params["w2"] + self.params["b2"]
        cache = {"x": x, "emb": emb, "flat": flat, "hidden": hidden}
        return logits, cache

    def loss_and_grads(self, x: np.ndarray, y: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
        logits, cache = self.forward(x)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

        batch_size = x.shape[0]
        loss = -np.log(probs[np.arange(batch_size), y] + 1e-12).mean()

        dlogits = probs
        dlogits[np.arange(batch_size), y] -= 1.0
        dlogits /= batch_size

        grads = {}
        hidden = cache["hidden"]
        flat = cache["flat"]

        grads["w2"] = hidden.T @ dlogits
        grads["b2"] = dlogits.sum(axis=0)

        dhidden = dlogits @ self.params["w2"].T
        dhidden_pre = dhidden * (1.0 - hidden * hidden)

        grads["w1"] = flat.T @ dhidden_pre
        grads["b1"] = dhidden_pre.sum(axis=0)

        dflat = dhidden_pre @ self.params["w1"].T
        demb = dflat.reshape(cache["emb"].shape)
        grads["embedding"] = np.zeros_like(self.params["embedding"])

        for position in range(self.config.context_size):
            np.add.at(grads["embedding"], x[:, position], demb[:, position, :])

        return float(loss), grads

    def step_adam(
        self,
        grads: dict[str, np.ndarray],
        learning_rate: float = 0.003,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        grad_clip: float = 1.0,
    ) -> None:
        self._adam_step += 1

        for name, grad in grads.items():
            grad = np.clip(grad, -grad_clip, grad_clip)
            self._adam_m[name] = beta1 * self._adam_m[name] + (1.0 - beta1) * grad
            self._adam_v[name] = beta2 * self._adam_v[name] + (1.0 - beta2) * (grad * grad)

            m_hat = self._adam_m[name] / (1.0 - beta1**self._adam_step)
            v_hat = self._adam_v[name] / (1.0 - beta2**self._adam_step)
            self.params[name] -= learning_rate * m_hat / (np.sqrt(v_hat) + eps)

    def predict_next(self, context: list[int], temperature: float = 0.8) -> np.ndarray:
        if len(context) != self.config.context_size:
            raise ValueError(f"Context must have {self.config.context_size} tokens.")

        x = np.array([context], dtype=np.int64)
        logits, _ = self.forward(x)
        logits = logits[0] / max(temperature, 1e-6)
        logits = logits - logits.max()
        probs = np.exp(logits)
        return probs / probs.sum()

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            config=np.array(
                [
                    self.config.vocab_size,
                    self.config.context_size,
                    self.config.embed_size,
                    self.config.hidden_size,
                    self.config.seed,
                ],
                dtype=np.int64,
            ),
            **self.params,
        )

    @classmethod
    def load(cls, path: str | Path) -> "TinyBrieModel":
        data = np.load(path)
        vocab_size, context_size, embed_size, hidden_size, seed = data["config"].tolist()
        model = cls(
            TinyConfig(
                vocab_size=int(vocab_size),
                context_size=int(context_size),
                embed_size=int(embed_size),
                hidden_size=int(hidden_size),
                seed=int(seed),
            )
        )
        for name in model.params:
            model.params[name] = data[name].astype(np.float64)
        return model
