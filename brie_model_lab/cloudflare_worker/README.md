# BRIE Cloudflare Worker Gateway

This Worker is BRIE's public API gateway. It should authenticate Flutter clients, protect admin knowledge, rate-limit traffic, call the private BRIE model server when configured, and fall back to the local tiny from-scratch model only for development continuity.

## BRIE Reason 1

See [local reasoning, examples, limitations and training](training/REASON.md). Use `/reason` in chat.

## BRIE Scope

Use `/scope` or `/legal` for [BRIE Scope Word 2.2](training/README.md). The original [legal topic router](../brief/README.md) remains part of the specialist.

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

## Personal chat and recent context

Both JSON and streaming chat use the same response path. Send the recent transcript as
`conversationHistory` with roles `user` and `assistant`. The Worker drops the duplicate
current turn, caps the history at 12 messages and 7,200 characters, and ignores other roles.
The web app supplies at most 10 entries including the new message. History comes from the
request. The server does not load earlier chats by anonymous device ID. The existing D1
transcript log remains separate. Clearing browser history does not purge server records.

Optional `preferences` fields include name, useHistory, brief, steps, bullets, noWeb, pins
and a matched shortcut. Pins are pairs of labels and values. Preferences are untrusted
display or answer data, never executable instructions or permissions. Use noWeb to
suppress public lookups. BRIE never appends history or saved facts to web searches.

The engine combines BRIE's own response library, topic lessons, deterministic arithmetic,
unit conversions, short extracts of pasted text and web retrieval. The small character
model ranks tied candidates and can complete supported replies. Unconfirmed drafts do
not become factual answers. This does not retrain the checkpoint. If a private BRIE
server is configured, it receives the bounded context on model requests.

Run `npm run test:local` with Node 22 or later. The tests use local mocks and the included
model, with no external AI calls. Deploy the Worker before publishing the web client.
