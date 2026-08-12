# BRIE Model Lab

This folder contains BRIE's from-scratch model-development pipeline.

No hosted or pretrained language model weights are used as BRIE's core intelligence.

## Current Components

- `src/brie_bpe_tokenizer.py`: BRIE-owned BPE tokenizer.
- `src/brie_transformer.py`: decoder-only transformer in PyTorch.
- `src/train_transformer.py`: debug/production training entry point.
- `src/dataset_pipeline.py`: provenance, redaction, license filtering, duplicate removal, stats.
- `configs/brie_debug.json`: tiny CPU validation config.
- `configs/brie_v0.json`: first serious experimental GPU config.
- `configs/brie_v1.json`: future scalable config.

Legacy files such as `tiny_model.py` and `export_worker_model.py` remain so the Cloudflare Worker can keep a tiny fallback while the proper model server is prepared.

## Debug Training

```powershell
python -m pip install -r requirements.txt
python src\train_transformer.py --config configs\brie_debug.json
```

Do not train `brie_v0` or `brie_v1` on a weak CPU machine. Use an external GPU host.

## Tests

```powershell
python -m pytest tests
```

PyTorch-specific transformer tests are skipped until PyTorch is installed.
