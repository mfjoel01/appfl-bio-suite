/**
 * Wire documents, schema version 1.
 *
 * Field names are the JSON field names, so they are snake_case. The JSON Schema files in
 * ../schemas are generated from the Python definitions, and a test in the Python suite
 * fails if a field here drifts from them.
 */

export type UpdateKind = "weights" | "delta";
export type RoundState = "open" | "merging" | "merged" | "failed";
export type FederationState = "running" | "paused" | "finished";

/** A model file in the federation's bucket, and how to check it arrived intact. */
export interface ModelRef {
  key: string;
  format: string;
  sha256: string;
  bytes: number;
}

/** What a site does locally in a round. `pipeline` is for the trainer (the Wasm module) only. */
export interface TrainingSettings {
  local_epochs: number | null;
  local_steps: number | null;
  batch_size: number;
  learning_rate: number;
  pipeline: Record<string, unknown>;
}

/** `getConfiguration()`: what this site should do now. */
export interface SiteConfiguration {
  schema_version: 1;
  kind: "browserfl.configuration";
  federation_id: string;
  site_id: string;
  federation_state: FederationState;
  selected: boolean;
  round: number | null;
  round_state: RoundState | null;
  base_version: number | null;
  uploaded: boolean;
  update_kind: UpdateKind | null;
  model: ModelRef | null;
  training: TrainingSettings | null;
  deadline: string | null;
  max_update_bytes: number | null;
}

/** `getStatus()`: where a round stands, from this site's point of view. */
export interface RoundStatus {
  schema_version: 1;
  kind: "browserfl.status";
  federation_id: string;
  site_id: string;
  round: number;
  round_state: RoundState;
  federation_state: FederationState;
  uploaded: boolean;
  uploaded_sites: number;
  selected_sites: number;
  new_version: number | null;
  next_round: number | null;
}

/** A short-lived signed object-store link, like an S3 presigned URL. */
export interface Link {
  schema_version: 1;
  kind: "browserfl.link";
  url: string;
  method: "GET" | "PUT";
  expires_at: string;
  headers: Record<string, string>;
}

/** The two upload links for one site and one round: the update, then its metadata. */
export interface UploadLinks {
  schema_version: 1;
  kind: "browserfl.upload-links";
  update: Link;
  meta: Link;
}

export interface ActionResult {
  schema_version: 1;
  kind: "browserfl.action";
  name: string;
  ok: boolean;
  detail: Record<string, unknown>;
}

/** The body of every non-2xx response from the platform's FL API. */
export interface ApiError {
  schema_version: 1;
  kind: "browserfl.error";
  code: string;
  message: string;
  retryable: boolean;
}

/** `meta.json`, uploaded next to `update.bin`. */
export interface UpdateMeta {
  schema_version: 1;
  kind: "browserfl.update";
  federation_id: string;
  site_id: string;
  round: number;
  base_version: number;
  update_kind: UpdateKind;
  format: string;
  sha256: string;
  bytes: number;
  sample_count: number | null;
  local_steps: number;
  train_seconds: number;
  sdk_version: string;
  timings_ms: Record<string, number>;
}
