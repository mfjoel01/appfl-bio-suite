import { expectDocument, Planet9Error } from "./errors.ts";
import type {
  ActionResult,
  ApiError,
  Link,
  RoundStatus,
  SiteConfiguration,
  UploadLinks,
} from "./types.ts";

/**
 * How the SDK reaches the Planet 9 FL API and the object store.
 *
 * `HttpTransport` speaks the routes Argonne proposed (docs/coordinator/planet9). If the
 * real Planet 9 API differs, implement this interface for it; nothing else changes.
 */
export interface Transport {
  configuration(): Promise<SiteConfiguration>;
  modelLink(round: number): Promise<Link>;
  uploadLinks(round: number): Promise<UploadLinks>;
  complete(round: number): Promise<RoundStatus>;
  status(round: number): Promise<RoundStatus>;
  action(name: string, body: Record<string, unknown>): Promise<ActionResult>;
  download(link: Link): Promise<Uint8Array>;
  upload(link: Link, body: Uint8Array): Promise<void>;
}

export interface HttpTransportOptions {
  /** The Planet 9 FL API's origin, e.g. "https://planet9.example.org". */
  baseUrl: string;
  federationId: string;
  /** The user's Planet 9 session token. Called before every API request. */
  getToken: () => string | Promise<string>;
  /** Injected for tests; defaults to the global fetch. */
  fetch?: typeof fetch;
  /** Retries after the first attempt, for network errors, 429, 5xx and retryable errors. */
  retries?: number;
  /** First retry delay; doubles each time, with jitter. */
  retryDelayMs?: number;
  /** Per-request timeout. */
  timeoutMs?: number;
}

const RETRY_STATUSES = new Set([408, 429, 500, 502, 503, 504]);

interface RequestOptions {
  body?: Uint8Array | string;
  headers?: Record<string, string>;
  auth?: boolean;
}

export class HttpTransport implements Transport {
  readonly baseUrl: string;
  readonly federationId: string;
  private readonly getToken: () => string | Promise<string>;
  private readonly fetchImpl: typeof fetch;
  private readonly retries: number;
  private readonly retryDelayMs: number;
  private readonly timeoutMs: number;

  constructor(options: HttpTransportOptions) {
    if (!/^[a-z0-9][a-z0-9-]{0,62}$/.test(options.federationId)) {
      throw new Planet9Error(0, "invalid_option", "federationId must be a lowercase id");
    }
    this.baseUrl = options.baseUrl.replace(/\/+$/, "");
    this.federationId = options.federationId;
    this.getToken = options.getToken;
    this.fetchImpl = options.fetch ?? globalThis.fetch.bind(globalThis);
    this.retries = options.retries ?? 3;
    this.retryDelayMs = options.retryDelayMs ?? 250;
    this.timeoutMs = options.timeoutMs ?? 60_000;
  }

  private api(path: string): string {
    return `${this.baseUrl}/api/fl/v1/federations/${this.federationId}/${path}`;
  }

  /** One HTTP exchange, retried with backoff when the failure is worth retrying. */
  async request(method: string, url: string, options: RequestOptions = {}): Promise<Uint8Array> {
    let delay = this.retryDelayMs;
    for (let attempt = 0; ; attempt++) {
      const headers: Record<string, string> = { ...(options.headers ?? {}) };
      if (options.auth) headers["Authorization"] = `Bearer ${await this.getToken()}`;
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), this.timeoutMs);
      let failure: Planet9Error;
      try {
        const response = await this.fetchImpl(url, {
          method,
          headers,
          body: options.body as BodyInit | undefined,
          signal: controller.signal,
        });
        const bytes = new Uint8Array(await response.arrayBuffer());
        if (response.ok) return bytes;
        failure = parseError(response.status, bytes);
        if (RETRY_STATUSES.has(response.status)) {
          failure = new Planet9Error(failure.status, failure.code, failure.message, true);
        }
      } catch (error) {
        if (error instanceof Planet9Error) throw error;
        const timedOut = controller.signal.aborted;
        failure = new Planet9Error(
          0,
          timedOut ? "timeout" : "network_error",
          timedOut ? `no response within ${this.timeoutMs} ms` : String(error),
          true,
        );
      } finally {
        clearTimeout(timer);
      }
      if (!failure.retryable || attempt >= this.retries) throw failure;
      await sleep(delay * (0.5 + Math.random()));
      delay *= 2;
    }
  }

  private async json<T>(method: string, path: string, kind: string, body?: unknown): Promise<T> {
    const options: RequestOptions = { auth: true };
    if (method === "POST") {
      options.body = JSON.stringify(body ?? {});
      options.headers = { "Content-Type": "application/json" };
    }
    const bytes = await this.request(method, this.api(path), options);
    let value: unknown;
    try {
      value = JSON.parse(new TextDecoder().decode(bytes));
    } catch {
      throw new Planet9Error(0, "invalid_response", `${path} did not return JSON`);
    }
    return expectDocument<T>(value, kind);
  }

  configuration(): Promise<SiteConfiguration> {
    return this.json<SiteConfiguration>("GET", "configuration", "planet9.configuration");
  }

  modelLink(round: number): Promise<Link> {
    return this.json<Link>("POST", `rounds/${round}/model-link`, "planet9.link");
  }

  uploadLinks(round: number): Promise<UploadLinks> {
    return this.json<UploadLinks>("POST", `rounds/${round}/upload-links`, "planet9.upload-links");
  }

  complete(round: number): Promise<RoundStatus> {
    return this.json<RoundStatus>("POST", `rounds/${round}/complete`, "planet9.status");
  }

  status(round: number): Promise<RoundStatus> {
    return this.json<RoundStatus>("GET", `rounds/${round}/status`, "planet9.status");
  }

  action(name: string, body: Record<string, unknown>): Promise<ActionResult> {
    return this.json<ActionResult>("POST", `actions/${encodeURIComponent(name)}`, "planet9.action", body);
  }

  download(link: Link): Promise<Uint8Array> {
    return this.request("GET", link.url, { headers: link.headers });
  }

  async upload(link: Link, body: Uint8Array): Promise<void> {
    await this.request("PUT", link.url, { body, headers: link.headers });
  }
}

function parseError(status: number, bytes: Uint8Array): Planet9Error {
  try {
    const value = JSON.parse(new TextDecoder().decode(bytes)) as ApiError;
    if (value && value.kind === "planet9.error") {
      return new Planet9Error(status, value.code, value.message, value.retryable);
    }
  } catch {
    // Not one of ours: a proxy, a load balancer, or S3 itself.
  }
  const text = new TextDecoder().decode(bytes.subarray(0, 200));
  return new Planet9Error(status, "http_error", text || `HTTP ${status}`);
}

export function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(new Planet9Error(0, "aborted", "stopped by the caller"));
    const timer = setTimeout(resolve, ms);
    signal?.addEventListener(
      "abort",
      () => {
        clearTimeout(timer);
        reject(new Planet9Error(0, "aborted", "stopped by the caller"));
      },
      { once: true },
    );
  });
}
