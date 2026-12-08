import assert from "node:assert/strict";
import { test } from "node:test";

import { Planet9Client, Planet9Error, sha256Hex } from "../src/index.ts";
import type {
  ActionResult,
  Link,
  RoundStatus,
  SiteConfiguration,
  Transport,
  UpdateMeta,
  UploadLinks,
} from "../src/index.ts";

const MODEL = new TextEncoder().encode("version-0-weights");

/** A two-round federation in memory, recording every call the client makes. */
class FakeFederation implements Transport {
  calls: string[] = [];
  uploads = new Map<string, Uint8Array>();
  round = 1;
  state: "open" | "merging" | "merged" = "open";
  rounds = 2;
  corruptDownload = false;
  pendingPolls = 1;
  sha = "";

  async configuration(): Promise<SiteConfiguration> {
    this.calls.push("configuration");
    this.sha ||= await sha256Hex(MODEL);
    const finished = this.round > this.rounds;
    return {
      schema_version: 1,
      kind: "planet9.configuration",
      federation_id: "fed",
      site_id: "site-a",
      federation_state: finished ? "finished" : "running",
      selected: true,
      round: finished ? this.rounds : this.round,
      round_state: finished ? "merged" : this.state,
      base_version: this.round - 1,
      uploaded: this.state !== "open",
      update_kind: "weights",
      model: { key: "models/v0/model.bin", format: "safetensors", sha256: this.sha, bytes: MODEL.byteLength },
      training: { local_epochs: 1, local_steps: null, batch_size: 32, learning_rate: 0.001, pipeline: { name: "toy" } },
      deadline: null,
      max_update_bytes: 1024,
    };
  }

  link(url: string, method: "GET" | "PUT"): Link {
    return { schema_version: 1, kind: "planet9.link", url, method, expires_at: "2030-01-01T00:00:00Z", headers: {} };
  }

  async modelLink(round: number): Promise<Link> {
    this.calls.push(`model-link ${round}`);
    return this.link(`mem://model/${round}`, "GET");
  }

  async uploadLinks(round: number): Promise<UploadLinks> {
    this.calls.push(`upload-links ${round}`);
    return {
      schema_version: 1,
      kind: "planet9.upload-links",
      update: this.link(`mem://update/${round}`, "PUT"),
      meta: this.link(`mem://meta/${round}`, "PUT"),
    };
  }

  async download(link: Link): Promise<Uint8Array> {
    this.calls.push(`download ${link.url}`);
    return this.corruptDownload ? new TextEncoder().encode("tampered-weights!") : MODEL;
  }

  async upload(link: Link, body: Uint8Array): Promise<void> {
    this.calls.push(`upload ${link.url}`);
    this.uploads.set(link.url, body);
  }

  status_(round: number): RoundStatus {
    return {
      schema_version: 1,
      kind: "planet9.status",
      federation_id: "fed",
      site_id: "site-a",
      round,
      round_state: round < this.round ? "merged" : this.state,
      federation_state: this.round > this.rounds ? "finished" : "running",
      uploaded: true,
      uploaded_sites: 1,
      selected_sites: 1,
      new_version: round < this.round ? round : null,
      next_round: null,
    };
  }

  async complete(round: number): Promise<RoundStatus> {
    this.calls.push(`complete ${round}`);
    this.state = "merging";
    return this.status_(round);
  }

  async status(round: number): Promise<RoundStatus> {
    this.calls.push(`status ${round}`);
    if (this.state === "merging" && this.pendingPolls-- <= 0) {
      this.round += 1;
      this.state = "open";
      this.pendingPolls = 1;
    }
    return this.status_(round);
  }

  async action(name: string, body: Record<string, unknown>): Promise<ActionResult> {
    this.calls.push(`action ${name}`);
    return { schema_version: 1, kind: "planet9.action", name, ok: true, detail: body };
  }
}

const trainer = async (model: Uint8Array) => ({
  update: new Uint8Array([...model].reverse()),
  sampleCount: 184,
  localSteps: 40,
  timingsMs: { copy_in: 1, train: 2500, copy_out: 1 },
});

test("updateGlobalModel uploads the update, then meta.json, then completes", async () => {
  const federation = new FakeFederation();
  const client = new Planet9Client(federation);
  const configuration = await client.getConfiguration();
  const update = new Uint8Array([1, 2, 3, 4]);
  const { meta, status } = await client.updateGlobalModel(configuration, update, {
    sampleCount: 184,
    localSteps: 40,
    trainSeconds: 2.5,
  });
  assert.deepEqual(federation.calls.slice(1), [
    "upload-links 1",
    "upload mem://update/1",
    "upload mem://meta/1",
    "complete 1",
  ]);
  const sent = JSON.parse(new TextDecoder().decode(federation.uploads.get("mem://meta/1"))) as UpdateMeta;
  assert.deepEqual(sent, meta);
  assert.equal(meta.sha256, await sha256Hex(update));
  assert.equal(meta.bytes, 4);
  assert.equal(meta.base_version, 0);
  assert.equal(meta.kind, "planet9.update");
  assert.equal(meta.sdk_version, "0.1.0");
  assert.equal(status.round_state, "merging");
});

test("a model that fails its sha256 check is never handed to the trainer", async () => {
  const federation = new FakeFederation();
  federation.corruptDownload = true;
  const client = new Planet9Client(federation);
  await assert.rejects(client.getGlobalModel(await client.getConfiguration()), (error: Planet9Error) => {
    assert.equal(error.code, "model_mismatch");
    return true;
  });
});

test("updates larger than the round allows are refused before any upload", async () => {
  const federation = new FakeFederation();
  const client = new Planet9Client(federation);
  const configuration = await client.getConfiguration();
  await assert.rejects(
    client.updateGlobalModel(configuration, new Uint8Array(2048), { localSteps: 1, trainSeconds: 0 }),
    /too_large/,
  );
  assert.equal(federation.uploads.size, 0);
});

test("participate trains once per round until the federation finishes", async () => {
  const federation = new FakeFederation();
  const client = new Planet9Client(federation);
  const seen: number[] = [];
  const run = await client.participate(trainer, { pollMs: 1, onRound: (r) => seen.push(r.round) });
  assert.deepEqual(seen, [1, 2]);
  assert.equal(run.federationState, "finished");
  assert.equal(run.rounds[0].newVersion, 1);
  assert.equal(run.rounds[1].baseVersion, 1);
  for (const step of ["model_link", "download", "verify", "copy_in", "train", "copy_out", "upload_update", "complete", "wait_for_merge"]) {
    assert.ok(step in run.rounds[0].timingsMs, `missing timing ${step}`);
  }
  const meta = JSON.parse(new TextDecoder().decode(federation.uploads.get("mem://meta/2"))) as UpdateMeta;
  assert.equal(meta.train_seconds, 2.5);
  assert.equal(meta.timings_ms.train, 2500);
});

test("waitForRound stops when the caller aborts", async () => {
  const federation = new FakeFederation();
  federation.state = "merging";
  federation.pendingPolls = 1_000_000;
  const client = new Planet9Client(federation);
  const controller = new AbortController();
  setTimeout(() => controller.abort(), 20);
  await assert.rejects(client.waitForRound(1, { pollMs: 5, signal: controller.signal }), /aborted/);
});

test("invokeCustomAction passes through", async () => {
  const client = new Planet9Client(new FakeFederation());
  const result = await client.invokeCustomAction("data-readiness", { report: { files: 3 } });
  assert.deepEqual(result.detail, { report: { files: 3 } });
});
