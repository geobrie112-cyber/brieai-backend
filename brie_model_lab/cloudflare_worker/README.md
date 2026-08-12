# BRIE Cloudflare Worker Gateway

This Worker is BRIE's public API gateway. It should authenticate Flutter clients, protect admin knowledge, rate-limit traffic, call the private BRIE model server when configured, and fall back to the local tiny from-scratch model only for development continuity.

## Public Endpoints

- `GET /health`
- `POST /v1/sessions/anonymous`
- `POST /v1/chat`
- `POST /v1/chat/stream`
- `POST /v1/projects/index`
- `POST /v1/projects/search`

`POST /teach` is intentionally removed and returns `410`.

## Admin Endpoints

- `POST /v1/admin/knowledge`
- `PUT /v1/admin/knowledge/:id`
- `DELETE /v1/admin/knowledge/:id`
- `GET /v1/admin/knowledge`

Admin endpoints require `X-BRIE-Admin-Key`.

## Required Secrets

- `SESSION_SIGNING_SECRET`
- `ADMIN_API_KEY`
- `MODEL_SERVER_SECRET`
- `GOOGLE_SEARCH_API_KEY`
- `GOOGLE_SEARCH_CX`

## Validate

```powershell
npm.cmd install
npm.cmd run test:local
npm.cmd run dry-run
```

Do not deploy the secured gateway until secrets, D1, and R2 are configured for the target environment.
