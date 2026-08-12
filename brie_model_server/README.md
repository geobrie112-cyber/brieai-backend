# BRIE Model Server

Private FastAPI runtime for BRIE-owned transformer checkpoints.

Cloudflare Worker is the public gateway. This server should not be exposed
directly in production.

## Endpoints

- `GET /health`
- `GET /model/info`
- `POST /v1/generate`
- `POST /v1/chat`
- `POST /v1/code/complete`
- `POST /v1/code/explain`
- `POST /v1/code/fix`
- `POST /v1/code/refactor`
- `POST /v1/code/tests`
- `POST /v1/chat/stream`

All private endpoints require:

```text
X-BRIE-Internal-Token: <BRIE_INTERNAL_API_SECRET>
```

## Development

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r brie_model_server\requirements.txt
set BRIE_INTERNAL_API_SECRET=dev-secret
uvicorn brie_model_server.main:app --reload
```

Without `BRIE_MODEL_CHECKPOINT` and `BRIE_TOKENIZER_PATH`, the server starts and
returns a clear unloaded-model response. Serious performance requires GPU
hosting and a trained BRIE checkpoint.
