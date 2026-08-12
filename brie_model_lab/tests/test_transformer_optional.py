from __future__ import annotations

import importlib.util

import pytest


pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="PyTorch is not installed in this environment.",
)


def test_transformer_forward_and_causal_mask() -> None:
    import torch

    from src.brie_transformer import BrieDecoderOnlyTransformer, BrieTransformerConfig

    config = BrieTransformerConfig(
        name="test",
        vocab_size=32,
        context_length=8,
        embedding_size=16,
        num_layers=1,
        num_heads=4,
        ffn_size=32,
        dropout=0.0,
    )
    model = BrieDecoderOnlyTransformer(config)
    x = torch.randint(0, config.vocab_size, (2, config.context_length))
    logits, loss = model(x, x)
    assert logits.shape == (2, config.context_length, config.vocab_size)
    assert loss is not None
    mask = model.blocks[0].attn.causal_mask[0, 0]
    assert torch.all(mask.triu(1) == 0)
