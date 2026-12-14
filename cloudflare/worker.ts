/**
 * Cloudflare entry point for GridSentinel.
 *
 * The Worker serves the built React console (frontend/dist) as static assets and
 * forwards every /api request to one FastAPI container. The container is the same
 * image the Dockerfile builds for Render; it holds the model in memory, so a single
 * instance serves everyone, and it sleeps after INACTIVITY_TIMEOUT_MS without traffic.
 *
 * Settings reach the container as environment variables (see containerEnv):
 * DATABASE_URL and API_KEYS are Worker secrets; the S3_* / AWS_* values for R2 are
 * passed only when all of them are set, otherwise the app keeps files on the
 * container's own disk, which is wiped when it sleeps.
 */
import { DurableObject } from "cloudflare:workers";

interface Env {
  ASSETS: Fetcher;
  BACKEND: DurableObjectNamespace<Backend>;
  // Secrets (wrangler secret put / dashboard).
  DATABASE_URL?: string;
  API_KEYS?: string;
  AWS_ACCESS_KEY_ID?: string;
  AWS_SECRET_ACCESS_KEY?: string;
  // Plain variables (wrangler.jsonc "vars").
  S3_BUCKET?: string;
  S3_ENDPOINT_URL?: string;
  S3_REGION?: string;
  RETENTION_DAYS?: string;
}

const PORT = 8000;
// The model and features take about 1.1 GB of memory; standard-1 has 4 GiB.
const INSTANCE = "standard-1";
const INACTIVITY_TIMEOUT_MS = 20 * 60 * 1000;
// Loading the model and scoring the demo customers takes ~12 s on a laptop and
// longer on half a vCPU; allow up to three minutes before giving up.
const READY_ATTEMPTS = 180;

function containerEnv(env: Env): Record<string, string> {
  const vars: Record<string, string> = {
    ENV: "production",
    RETENTION_DAYS: env.RETENTION_DAYS ?? "90",
  };
  if (env.DATABASE_URL) vars.DATABASE_URL = env.DATABASE_URL;
  if (env.API_KEYS) vars.API_KEYS = env.API_KEYS;
  const r2 = [env.S3_BUCKET, env.S3_ENDPOINT_URL, env.AWS_ACCESS_KEY_ID, env.AWS_SECRET_ACCESS_KEY];
  if (r2.every(Boolean)) {
    vars.S3_BUCKET = env.S3_BUCKET!;
    vars.S3_ENDPOINT_URL = env.S3_ENDPOINT_URL!;
    vars.S3_REGION = env.S3_REGION ?? "auto";
    vars.AWS_ACCESS_KEY_ID = env.AWS_ACCESS_KEY_ID!;
    vars.AWS_SECRET_ACCESS_KEY = env.AWS_SECRET_ACCESS_KEY!;
  }
  return vars;
}

async function settingsFingerprint(vars: Record<string, string>): Promise<string> {
  const text = JSON.stringify(Object.entries(vars).sort());
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

export class Backend extends DurableObject<Env> {
  private starting: Promise<void> | undefined;

  constructor(ctx: DurableObjectState, env: Env) {
    super(ctx, env);
    const container = ctx.container!;
    if (container.running) {
      void ctx.blockConcurrencyWhile(() => container.setInactivityTimeout(INACTIVITY_TIMEOUT_MS));
    }
  }

  async fetch(request: Request): Promise<Response> {
    // Concurrent requests share one startup and readiness check.
    this.starting ??= this.startAndWaitForPort().finally(() => {
      this.starting = undefined;
    });
    try {
      await this.starting;
    } catch (error) {
      return Response.json(
        { detail: "The backend is starting or failed to start; try again in a minute.", error: String(error) },
        { status: 503, headers: { "Retry-After": "30" } },
      );
    }

    const url = new URL(request.url);
    url.protocol = "http:";
    url.host = "container";
    const forwarded = new Request(url, request);
    forwarded.headers.delete("host");
    return this.ctx.container!.getTcpPort(PORT).fetch(forwarded);
  }

  private async startAndWaitForPort(): Promise<void> {
    const container = this.ctx.container!;
    const env = containerEnv(this.env);
    // A running container keeps the image and settings it started with. When a new
    // image is deployed or a secret or variable changes, the fingerprint differs and
    // the container is replaced.
    const fingerprint = await settingsFingerprint({ ...env, IMAGE: container.images.base });
    if (container.running && (await this.ctx.storage.get<string>("settings")) !== fingerprint) {
      await container.destroy("Settings changed");
    }
    if (!container.running) {
      container.start({
        image: container.images.base,
        instance: INSTANCE,
        // Needed for Neon (PostgreSQL) and R2.
        enableInternet: true,
        env,
      });
      await this.ctx.storage.put("settings", fingerprint);
    }
    await container.setInactivityTimeout(INACTIVITY_TIMEOUT_MS);

    const port = container.getTcpPort(PORT);
    let lastError: unknown;
    for (let attempt = 0; attempt < READY_ATTEMPTS; attempt++) {
      try {
        const response = await port.fetch("http://container/api/health", { signal: AbortSignal.timeout(2000) });
        await response.body?.cancel();
        // 503 means the API is up but still warming the model; keep waiting.
        if (response.ok) return;
        lastError = new Error(`Health check returned ${response.status}`);
      } catch (error) {
        lastError = error;
      }
      await scheduler.wait(1000);
    }
    throw new Error(`Container did not become ready on port ${PORT}`, { cause: lastError });
  }
}

export default {
  fetch(request: Request, env: Env): Promise<Response> {
    const { pathname } = new URL(request.url);
    if (pathname === "/api" || pathname.startsWith("/api/")) {
      // One instance: the model and scoring state live in its memory.
      return env.BACKEND.getByName("main").fetch(request);
    }
    return env.ASSETS.fetch(request);
  },
} satisfies ExportedHandler<Env>;
