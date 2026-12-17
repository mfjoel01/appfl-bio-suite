/**
 * Read and write safetensors, the model format of the hello world.
 *
 * This is for trainers. The client never decodes a model: model files are opaque to it.
 * The checks match the Python codec, so a file one side accepts the other side accepts.
 */

export type DType = "F64" | "F32" | "F16" | "I64" | "I32" | "I16" | "I8" | "U8" | "BOOL";

/** A tensor as raw little-endian bytes. Use `toFloat32` / `fromFloat32` for float math. */
export interface Tensor {
  dtype: DType;
  shape: number[];
  data: Uint8Array;
}

const ITEMSIZE: Record<DType, number> = {
  F64: 8, F32: 4, F16: 2, I64: 8, I32: 4, I16: 2, I8: 1, U8: 1, BOOL: 1,
};
const MAX_HEADER_BYTES = 16 * 1024 * 1024;

export class SafetensorsError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "SafetensorsError";
  }
}

const product = (shape: number[]): number => shape.reduce((a, b) => a * b, 1);

export function decodeSafetensors(bytes: Uint8Array): {
  tensors: Map<string, Tensor>;
  metadata: Record<string, string>;
} {
  if (bytes.byteLength < 8) throw new SafetensorsError("file is shorter than a safetensors header");
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLength = Number(view.getBigUint64(0, true));
  if (headerLength > MAX_HEADER_BYTES || headerLength > bytes.byteLength - 8) {
    throw new SafetensorsError("safetensors header length is out of range");
  }
  let header: Record<string, unknown>;
  try {
    header = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes.subarray(8, 8 + headerLength)));
  } catch {
    throw new SafetensorsError("safetensors header is not JSON");
  }
  if (typeof header !== "object" || header === null || Array.isArray(header)) {
    throw new SafetensorsError("safetensors header must be a JSON object");
  }
  const metadata = (header.__metadata__ ?? {}) as Record<string, string>;
  delete header.__metadata__;
  if (typeof metadata !== "object" || Object.values(metadata).some((v) => typeof v !== "string")) {
    throw new SafetensorsError("safetensors metadata must map strings to strings");
  }
  const body = bytes.subarray(8 + headerLength);
  const spans: Array<[number, number, string]> = [];
  const tensors = new Map<string, Tensor>();
  for (const [name, raw] of Object.entries(header)) {
    const entry = raw as { dtype?: unknown; shape?: unknown; data_offsets?: unknown };
    const keys = Object.keys(entry ?? {}).sort().join(",");
    if (!name || keys !== "data_offsets,dtype,shape") {
      throw new SafetensorsError(`tensor ${name} has a malformed header entry`);
    }
    const dtype = entry.dtype as DType;
    if (!(dtype in ITEMSIZE)) throw new SafetensorsError(`tensor ${name} has unsupported dtype ${dtype}`);
    const shape = entry.shape as number[];
    if (!Array.isArray(shape) || !shape.every((d) => Number.isInteger(d) && d >= 0)) {
      throw new SafetensorsError(`tensor ${name} has an invalid shape`);
    }
    const offsets = entry.data_offsets as number[];
    if (
      !Array.isArray(offsets) ||
      offsets.length !== 2 ||
      !offsets.every(Number.isInteger) ||
      !(0 <= offsets[0] && offsets[0] <= offsets[1] && offsets[1] <= body.byteLength)
    ) {
      throw new SafetensorsError(`tensor ${name} has invalid data offsets`);
    }
    if (product(shape) * ITEMSIZE[dtype] !== offsets[1] - offsets[0]) {
      throw new SafetensorsError(`tensor ${name}: shape and byte length disagree`);
    }
    spans.push([offsets[0], offsets[1], name]);
    // slice() copies into a fresh, aligned buffer, so typed-array views on it are safe.
    tensors.set(name, { dtype, shape: [...shape], data: body.slice(offsets[0], offsets[1]) });
  }
  let position = 0;
  for (const [begin, end, name] of spans.sort((a, b) => a[0] - b[0] || a[1] - b[1])) {
    if (begin !== position) throw new SafetensorsError(`tensor ${name} overlaps another or leaves a gap`);
    position = end;
  }
  if (position !== body.byteLength) throw new SafetensorsError("safetensors data has unindexed trailing bytes");
  return { tensors, metadata };
}

/** Write tensors in the order given, so equal inputs give equal bytes (as in Python). */
export function encodeSafetensors(
  tensors: Map<string, Tensor> | Record<string, Tensor>,
  metadata?: Record<string, string>,
): Uint8Array {
  const entries = tensors instanceof Map ? [...tensors.entries()] : Object.entries(tensors);
  const header: Record<string, unknown> = {};
  let offset = 0;
  for (const [name, tensor] of entries) {
    if (!name || name === "__metadata__") throw new SafetensorsError(`invalid tensor name ${name}`);
    if (product(tensor.shape) * ITEMSIZE[tensor.dtype] !== tensor.data.byteLength) {
      throw new SafetensorsError(`tensor ${name}: shape and byte length disagree`);
    }
    header[name] = {
      dtype: tensor.dtype,
      shape: tensor.shape,
      data_offsets: [offset, offset + tensor.data.byteLength],
    };
    offset += tensor.data.byteLength;
  }
  if (metadata && Object.keys(metadata).length) header.__metadata__ = metadata;
  let json = JSON.stringify(header);
  json += " ".repeat((8 - (new TextEncoder().encode(json).byteLength % 8)) % 8);
  const headerBytes = new TextEncoder().encode(json);
  const out = new Uint8Array(8 + headerBytes.byteLength + offset);
  new DataView(out.buffer).setBigUint64(0, BigInt(headerBytes.byteLength), true);
  out.set(headerBytes, 8);
  let position = 8 + headerBytes.byteLength;
  for (const [, tensor] of entries) {
    out.set(tensor.data, position);
    position += tensor.data.byteLength;
  }
  return out;
}

/** A Float32Array copy of an F32 tensor's values (little-endian hosts, which is every browser). */
export function toFloat32(tensor: Tensor): Float32Array {
  if (tensor.dtype !== "F32") throw new SafetensorsError(`expected F32, got ${tensor.dtype}`);
  return new Float32Array(tensor.data.slice().buffer);
}

export function fromFloat32(shape: number[], values: Float32Array): Tensor {
  if (product(shape) !== values.length) throw new SafetensorsError("shape does not match values");
  return { dtype: "F32", shape: [...shape], data: new Uint8Array(values.slice().buffer) };
}
