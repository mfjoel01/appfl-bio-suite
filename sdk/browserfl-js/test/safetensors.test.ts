import assert from "node:assert/strict";
import { test } from "node:test";

import {
  decodeSafetensors,
  encodeSafetensors,
  fromFloat32,
  SafetensorsError,
  toFloat32,
} from "../src/index.ts";

test("tensors and metadata round trip, with the header padded to 8 bytes", () => {
  const weights = fromFloat32([2, 3], new Float32Array([1, 2, 3, 4, 5, 6]));
  const counts = { dtype: "I64" as const, shape: [2], data: new Uint8Array(new BigInt64Array([7n, -1n]).buffer) };
  const bytes = encodeSafetensors({ w: weights, counts }, { version: "3" });
  const headerLength = Number(new DataView(bytes.buffer).getBigUint64(0, true));
  assert.equal(headerLength % 8, 0);
  const { tensors, metadata } = decodeSafetensors(bytes);
  assert.deepEqual(metadata, { version: "3" });
  assert.deepEqual([...tensors.keys()], ["w", "counts"]);
  assert.deepEqual([...toFloat32(tensors.get("w")!)], [1, 2, 3, 4, 5, 6]);
  assert.deepEqual([...new BigInt64Array(tensors.get("counts")!.data.buffer)], [7n, -1n]);
  assert.deepEqual(encodeSafetensors(tensors, metadata), bytes);
});

function file(header: object, body: number[] = []): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(header));
  const out = new Uint8Array(8 + json.byteLength + body.length);
  new DataView(out.buffer).setBigUint64(0, BigInt(json.byteLength), true);
  out.set(json, 8);
  out.set(body, 8 + json.byteLength);
  return out;
}

test("malformed files are refused before any tensor is built", () => {
  const cases: Array<[Uint8Array, RegExp]> = [
    [new Uint8Array(3), /shorter/],
    [file({ a: { dtype: "Q8", shape: [1], data_offsets: [0, 1] } }, [1]), /dtype/],
    [file({ a: { dtype: "F32", shape: [2], data_offsets: [0, 4] } }, [1, 2, 3, 4]), /disagree/],
    [file({ a: { dtype: "U8", shape: [1], data_offsets: [0, 2] } }, [1]), /offsets/],
    [
      file(
        { a: { dtype: "U8", shape: [2], data_offsets: [0, 2] }, b: { dtype: "U8", shape: [2], data_offsets: [1, 3] } },
        [1, 2, 3],
      ),
      /overlaps/,
    ],
    [file({ a: { dtype: "U8", shape: [1], data_offsets: [0, 1] } }, [1, 2]), /trailing/],
  ];
  for (const [bytes, message] of cases) {
    assert.throws(() => decodeSafetensors(bytes), (error: Error) => error instanceof SafetensorsError && message.test(error.message));
  }
});
