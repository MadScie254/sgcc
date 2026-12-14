# Deploying on Cloudflare

Live: https://gridsentinel.dmwanjala254.workers.dev

## Layout

- **Worker** (`cloudflare/worker.ts`): serves the built console (`frontend/dist`) and
  forwards every `/api` request to the backend container.
- **Container**: the image from `Dockerfile` (FastAPI + model), one instance named
  `main`, size `standard-1` (1/2 vCPU, 4 GiB; the app uses about 1 GB). It sleeps after
  20 idle minutes; the first request after that waits for a cold start (about 40 s).
- **Database**: Neon PostgreSQL, database `sgcc`, role `sgcc_app` (project
  `neon-lime-notebook`), passed as the `DATABASE_URL` secret.
- **Files**: R2 bucket `sgcc-files`. Used only once the R2 keys are set (below);
  until then uploads and PDF reports live on the container disk and vanish when it sleeps.

## Settings

| Name | Kind | Value |
| --- | --- | --- |
| `DATABASE_URL` | secret | Neon connection string |
| `API_KEYS` | secret | JSON list from `python scripts/make_api_key.py <name> <role>` |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | secret | R2 API token (Object Read & Write on `sgcc-files`) |
| `S3_BUCKET`, `S3_ENDPOINT_URL`, `S3_REGION`, `RETENTION_DAYS` | var | in `wrangler.jsonc` |

Set a secret with `npx wrangler secret put NAME`, or in the dashboard under
Workers & Pages > gridsentinel > Settings > Variables and Secrets. A changed secret
restarts the container on the next request (the Worker compares a fingerprint of the settings).

## Deploy

```
cd frontend && npm ci && npm run build && cd ..
npx wrangler deploy
```

Wrangler builds the image with Docker (linux/amd64) and pushes it to Cloudflare's registry.

### From a sandbox whose proxy rewrites the Authorization header

The static-asset upload sends its own token and fails with 401 behind such a proxy.
The first deploy was done by building the image locally, pushing it with
`npx wrangler containers push gridsentinel:<tag>`, and deploying a generated config
that points `images.base` at the pushed digest and bundles the three frontend files
into the Worker (Text modules) instead of the `assets` block. Behaviour is the same.
