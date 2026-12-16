# vim-pdf sync relay

The contract is section "Sync" of `detachtools/chrome/vim-pdf/index.md`. The relay is `worker/pdf-sync.ts` (the Durable Object `PdfSyncRoom` and the `/pdf-sync/` router) and `worker/pdf-sync-wire.ts` (request parsing, base64url and the Ed25519 check).

Run the relay offline, with no Cloudflare login:

```sh
pnpm exec wrangler dev -c worker/pdf-sync.dev.toml --port 8791 --local
```

## Replay

From the repository root:

```sh
bun docs/verification/pdf-sync/replay.ts
```

The script starts the dev relay on port 8792 (`PDF_SYNC_E2E_PORT`) with a new temporary `--persist-to` directory. `PDF_SYNC_RELAY=<url>` tests a relay that already runs. It makes real room secrets, write keys and device keys, seals entries with AES-256-GCM and signs them as the contract says. Then it checks reads, appends, signatures, compaction, websocket frames and the size limits over HTTP and WebSocket. It writes `artifacts/replay.txt` and the relay output in `artifacts/relay.log`.

2026-12-16: 39 passed, 0 failed.
