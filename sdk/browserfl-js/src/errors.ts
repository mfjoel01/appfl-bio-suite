/** Every failure the SDK reports. `code` is the API's error code or one of the SDK's own. */
export class SiteError extends Error {
  readonly status: number;
  readonly code: string;
  readonly retryable: boolean;

  constructor(status: number, code: string, message: string, retryable = false) {
    super(`${status} ${code}: ${message}`);
    this.name = "SiteError";
    this.status = status;
    this.code = code;
    this.retryable = retryable;
  }
}

/** Check that a response is the document we asked for before using it. */
export function expectDocument<T>(value: unknown, kind: string): T {
  if (
    typeof value !== "object" ||
    value === null ||
    (value as { kind?: unknown }).kind !== kind ||
    (value as { schema_version?: unknown }).schema_version !== 1
  ) {
    throw new SiteError(0, "invalid_response", `expected a ${kind} document, version 1`);
  }
  return value as T;
}
