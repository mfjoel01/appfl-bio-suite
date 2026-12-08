import { Planet9Error } from "./errors.ts";
import { sha256Hex } from "./hash.ts";
import { HttpTransport, sleep } from "./transport.ts";
import type { HttpTransportOptions, Transport } from "./transport.ts";
import type {
  ActionResult,
  RoundStatus,
  SiteConfiguration,
  UpdateMeta,
} from "./types.ts";

export const SDK_VERSION = "0.1.0";

/** Milliseconds per named step. Sent to the coordinator in meta.json for benchmarking. */
export type Timings = Record<string, number>;

/** What the page's trainer (the Wasm module) returns after local training. */
export interface TrainerResult {
  /** The update, in the federation's model format. The SDK never looks inside it. */
  update: Uint8Array;
  /** Patients or samples trained on. Leave it out if the site cannot share a count. */
  sampleCount?: number | null;
  localSteps: number;
  /** Steps the trainer timed itself, such as "copy_in", "train" and "copy_out". */
  timingsMs?: Timings;
}

/** Train on this site's own data, starting from version N. Patient data stays inside it. */
export type Trainer = (
  model: Uint8Array,
  configuration: SiteConfiguration,
) => Promise<TrainerResult>;

export interface UpdateInfo {
  sampleCount?: number | null;
  localSteps: number;
  trainSeconds: number;
  timingsMs?: Timings;
}

export interface RoundRecord {
  round: number;
  baseVersion: number;
  roundState: RoundStatus["round_state"];
  newVersion: number | null;
  bytesDown: number;
  bytesUp: number;
  timingsMs: Timings;
}

export interface SiteRun {
  siteId: string;
  federationState: SiteConfiguration["federation_state"];
  rounds: RoundRecord[];
}

export interface WaitOptions {
  pollMs?: number;
  timeoutMs?: number;
  signal?: AbortSignal;
}

export interface ParticipateOptions extends WaitOptions {
  /** Called after each round this site took part in. */
  onRound?: (record: RoundRecord) => void;
  /** Stop after this many rounds, for tests and demos. */
  maxRounds?: number;
}

const now = (): number => (globalThis.performance ?? Date).now();
const round3 = (ms: number): number => Math.round(ms * 1000) / 1000;

/**
 * The site's side of an APPFL federation in Planet 9.
 *
 * The method names follow APPFL's client calls, so page code stays the same when the
 * coordinator moves from step 1 (merge job per round) to step 2 (long-running APPFL).
 */
export class Planet9Client {
  readonly transport: Transport;
  readonly sdkVersion: string;

  constructor(transport: Transport, options: { sdkVersion?: string } = {}) {
    this.transport = transport;
    this.sdkVersion = options.sdkVersion ?? SDK_VERSION;
  }

  /** A client that talks HTTP to the Planet 9 FL API. */
  static http(options: HttpTransportOptions): Planet9Client {
    return new Planet9Client(new HttpTransport(options));
  }

  /** APPFL `GetConfiguration`: the round, its base version and the training settings. */
  getConfiguration(): Promise<SiteConfiguration> {
    return this.transport.configuration();
  }

  /** APPFL `GetGlobalModel`: download version N through a signed link and check it. */
  async getGlobalModel(
    configuration: SiteConfiguration,
  ): Promise<{ model: Uint8Array; timingsMs: Timings }> {
    const { round, model: ref } = configuration;
    if (round === null || ref === null) {
      throw new Planet9Error(0, "no_model", "this site has no model to download right now");
    }
    const timings: Timings = {};
    let start = now();
    const link = await this.transport.modelLink(round);
    timings.model_link = round3(now() - start);
    start = now();
    const model = await this.transport.download(link);
    timings.download = round3(now() - start);
    start = now();
    if (model.byteLength !== ref.bytes || (await sha256Hex(model)) !== ref.sha256) {
      throw new Planet9Error(0, "model_mismatch", "the downloaded model failed its sha256 check", true);
    }
    timings.verify = round3(now() - start);
    return { model, timingsMs: timings };
  }

  /**
   * APPFL `UpdateGlobalModel`: upload the update and its meta.json through signed links,
   * then tell the API this site is done. Returns the round's status.
   */
  async updateGlobalModel(
    configuration: SiteConfiguration,
    update: Uint8Array,
    info: UpdateInfo,
  ): Promise<{ status: RoundStatus; meta: UpdateMeta; timingsMs: Timings }> {
    const { round, base_version, update_kind, model } = configuration;
    if (round === null || base_version === null || update_kind === null || model === null) {
      throw new Planet9Error(0, "not_selected", "this site is not in an open round");
    }
    if (configuration.max_update_bytes !== null && update.byteLength > configuration.max_update_bytes) {
      throw new Planet9Error(0, "too_large", `the update is over ${configuration.max_update_bytes} bytes`);
    }
    const timings: Timings = {};
    let start = now();
    const meta: UpdateMeta = {
      schema_version: 1,
      kind: "planet9.update",
      federation_id: configuration.federation_id,
      site_id: configuration.site_id,
      round,
      base_version,
      update_kind,
      format: model.format,
      sha256: await sha256Hex(update),
      bytes: update.byteLength,
      sample_count: info.sampleCount ?? null,
      local_steps: info.localSteps,
      train_seconds: info.trainSeconds,
      sdk_version: this.sdkVersion,
      timings_ms: info.timingsMs ?? {},
    };
    timings.hash = round3(now() - start);
    start = now();
    const links = await this.transport.uploadLinks(round);
    timings.upload_links = round3(now() - start);
    start = now();
    await this.transport.upload(links.update, update);
    timings.upload_update = round3(now() - start);
    start = now();
    await this.transport.upload(links.meta, new TextEncoder().encode(JSON.stringify(meta)));
    timings.upload_meta = round3(now() - start);
    start = now();
    const status = await this.transport.complete(round);
    timings.complete = round3(now() - start);
    return { status, meta, timingsMs: timings };
  }

  /** Where the round stands. Client-driven: the site asks, the coordinator never calls in. */
  getStatus(round: number): Promise<RoundStatus> {
    return this.transport.status(round);
  }

  /** APPFL `InvokeCustomAction`: extras such as a data readiness report or leaving. */
  invokeCustomAction(name: string, body: Record<string, unknown> = {}): Promise<ActionResult> {
    return this.transport.action(name, body);
  }

  /** Poll until the round is merged or failed, or the federation stops running. */
  async waitForRound(round: number, options: WaitOptions = {}): Promise<RoundStatus> {
    const pollMs = options.pollMs ?? 5_000;
    const deadline = now() + (options.timeoutMs ?? 24 * 3600 * 1000);
    for (;;) {
      const status = await this.getStatus(round);
      if (
        status.round_state === "merged" ||
        status.round_state === "failed" ||
        status.federation_state !== "running"
      ) {
        return status;
      }
      if (now() > deadline) {
        throw new Planet9Error(0, "timeout", `round ${round} did not finish in time`);
      }
      await sleep(pollMs, options.signal);
    }
  }

  /**
   * Take part in every round this site is selected for, until the federation stops,
   * the caller aborts, or `maxRounds` rounds are done.
   */
  async participate(trainer: Trainer, options: ParticipateOptions = {}): Promise<SiteRun> {
    let configuration = await this.getConfiguration();
    const run: SiteRun = {
      siteId: configuration.site_id,
      federationState: configuration.federation_state,
      rounds: [],
    };
    while (configuration.federation_state === "running") {
      if (options.maxRounds !== undefined && run.rounds.length >= options.maxRounds) break;
      const round = configuration.round;
      const ready =
        round !== null &&
        configuration.selected &&
        configuration.round_state === "open" &&
        !configuration.uploaded;
      if (!ready) {
        if (round !== null) await this.waitForRound(round, options);
        else await sleep(options.pollMs ?? 5_000, options.signal);
        configuration = await this.getConfiguration();
        continue;
      }
      const timings: Timings = {};
      const downloaded = await this.getGlobalModel(configuration);
      Object.assign(timings, downloaded.timingsMs);
      const trained = await trainer(downloaded.model, configuration);
      Object.assign(timings, trained.timingsMs ?? {});
      const trainSeconds = (trained.timingsMs?.train ?? 0) / 1000;
      const uploaded = await this.updateGlobalModel(configuration, trained.update, {
        sampleCount: trained.sampleCount,
        localSteps: trained.localSteps,
        trainSeconds,
        timingsMs: { ...timings },
      });
      Object.assign(timings, uploaded.timingsMs);
      const start = now();
      const status = await this.waitForRound(round as number, options);
      timings.wait_for_merge = round3(now() - start);
      const record: RoundRecord = {
        round: round as number,
        baseVersion: configuration.base_version as number,
        roundState: status.round_state,
        newVersion: status.new_version,
        bytesDown: downloaded.model.byteLength,
        bytesUp: trained.update.byteLength,
        timingsMs: timings,
      };
      run.rounds.push(record);
      options.onRound?.(record);
      configuration = await this.getConfiguration();
      if (status.round_state === "failed") break;
    }
    run.federationState = configuration.federation_state;
    return run;
  }
}
