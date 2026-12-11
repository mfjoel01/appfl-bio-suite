import assert from "node:assert/strict";
import { test } from "node:test";

import { HttpTransport, SiteError } from "../src/index.ts";

type Reply = { status: number; body: unknown } | Error;

/** A fetch that answers from a script and records what it was asked. */
function scripted(replies: Reply[]) {
  const seen: Array<{ url: string; init: RequestInit }> = [];
  const fetchImpl = (async (url: string, init: RequestInit) => {
    seen.push({ url, init });
    const reply = replies.shift();
    if (reply === undefined) throw new Error("script ran out");
    if (reply instanceof Error) throw reply;
    const text = typeof reply.body === "string" ? reply.body : JSON.stringify(reply.body);
    return new Response(text, { status: reply.status });
  }) as unknown as typeof fetch;
  return { fetchImpl, seen };
}

const configuration = {
  schema_version: 1,
  kind: "browserfl.configuration",
  federation_id: "fed",
  site_id: "site-a",
  federation_state: "running",
  selected: false,
};
const apiError = (code: string, retryable = false) => ({
  schema_version: 1,
  kind: "browserfl.error",
  code,
  message: code,
  retryable,
});

function transport(replies: Reply[], retries = 3) {
  const { fetchImpl, seen } = scripted(replies);
  const t = new HttpTransport({
    baseUrl: "https://browserfl.test/",
    federationId: "fed",
    getToken: async () => "session-token",
    fetch: fetchImpl,
    retries,
    retryDelayMs: 1,
  });
  return { t, seen };
}

test("API calls carry the session token and hit the proposed routes", async () => {
  const { t, seen } = transport([{ status: 200, body: configuration }]);
  const result = await t.configuration();
  assert.equal(result.site_id, "site-a");
  assert.equal(seen[0].url, "https://browserfl.test/api/fl/v1/federations/fed/configuration");
  assert.equal((seen[0].init.headers as Record<string, string>).Authorization, "Bearer session-token");
});

test("signed-link calls send no session token", async () => {
  const { t, seen } = transport([{ status: 200, body: "bytes" }]);
  const link = { schema_version: 1, kind: "browserfl.link", url: "https://bucket.test/k?sig=1", method: "GET", expires_at: "", headers: {} } as const;
  const data = await t.download(link);
  assert.equal(new TextDecoder().decode(data), "bytes");
  assert.equal((seen[0].init.headers as Record<string, string>).Authorization, undefined);
});

test("network errors, 503 and retryable API errors are retried", async () => {
  const { t, seen } = transport([
    new TypeError("fetch failed"),
    { status: 503, body: "busy" },
    { status: 409, body: apiError("try_again", true) },
    { status: 200, body: configuration },
  ]);
  await t.configuration();
  assert.equal(seen.length, 4);
});

test("a refusal is not retried and keeps the API's error code", async () => {
  const { t, seen } = transport([{ status: 403, body: apiError("not_selected") }]);
  await assert.rejects(t.uploadLinks(3), (error: SiteError) => {
    assert.equal(error.code, "not_selected");
    assert.equal(error.status, 403);
    return true;
  });
  assert.equal(seen.length, 1);
});

test("retries stop after the configured number", async () => {
  const { t, seen } = transport([{ status: 502, body: "" }, { status: 502, body: "" }], 1);
  await assert.rejects(t.status(1), (error: SiteError) => error.status === 502);
  assert.equal(seen.length, 2);
});

test("a response of the wrong kind is refused", async () => {
  const { t } = transport([{ status: 200, body: { ...configuration, kind: "browserfl.status" } }]);
  await assert.rejects(t.configuration(), /invalid_response/);
});

test("federation ids are checked before any request", () => {
  assert.throws(
    () => new HttpTransport({ baseUrl: "https://x", federationId: "Bad Id", getToken: () => "" }),
    /invalid_option/,
  );
});
