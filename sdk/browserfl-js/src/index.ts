/**
 * APPFL's JavaScript SDK for browser-based federated learning platforms.
 *
 * The SDK is the site's communicator: it makes every network call a site makes, through
 * the platform's FL API and short-lived signed links. The Wasm module is the trainer, and
 * model files are opaque to the SDK. See ../README.md.
 */

export { SiteClient, SDK_VERSION } from "./client.ts";
export type {
  ParticipateOptions,
  RoundRecord,
  SiteRun,
  Timings,
  Trainer,
  TrainerResult,
  UpdateInfo,
  WaitOptions,
} from "./client.ts";
export { SiteError } from "./errors.ts";
export { sha256Hex } from "./hash.ts";
export { HttpTransport } from "./transport.ts";
export type { HttpTransportOptions, Transport } from "./transport.ts";
export {
  decodeSafetensors,
  encodeSafetensors,
  fromFloat32,
  SafetensorsError,
  toFloat32,
} from "./safetensors.ts";
export type { DType, Tensor } from "./safetensors.ts";
export type {
  ActionResult,
  ApiError,
  FederationState,
  Link,
  ModelRef,
  RoundState,
  RoundStatus,
  SiteConfiguration,
  TrainingSettings,
  UpdateKind,
  UpdateMeta,
  UploadLinks,
} from "./types.ts";
