// A browser site: the SDK makes the network calls, a Wasm module holds and changes the
// weights. Each round times the copies between JavaScript and Wasm memory, which is the
// cost St. Jude asked to measure before deciding where networking lives.
//
// Results land on window.__planet9 for the test harness, and in the page's log.
import { decodeSafetensors, encodeSafetensors, Planet9Client } from "../../dist/index.js";
import { instantiateNudge } from "./nudge-wasm.js";

const params = new URLSearchParams(location.search);
const log = (line) => {
  document.getElementById("log").textContent += `${line}\n`;
};
const state = (window.__planet9 = { done: false, result: null, error: null });
const wasm = await instantiateNudge();
const PAGE = 65536;

function ensureCapacity(bytes) {
  const pages = Math.ceil(bytes / PAGE) - wasm.memory.buffer.byteLength / PAGE;
  if (pages > 0) wasm.memory.grow(pages);
}

/** Load float32 tensors into Wasm memory, change them there, copy them back out. */
function makeTrainer(nudge, sampleCount) {
  return async (model, configuration) => {
    const timings = {};
    let start = performance.now();
    const { tensors, metadata } = decodeSafetensors(model);
    timings.decode = performance.now() - start;
    const floats = [...tensors].filter(([, tensor]) => tensor.dtype === "F32");
    ensureCapacity(floats.reduce((total, [, tensor]) => total + tensor.data.byteLength, 0));

    start = performance.now();
    let heap = new Uint8Array(wasm.memory.buffer);
    const placed = [];
    let offset = 0;
    for (const [name, tensor] of floats) {
      heap.set(tensor.data, offset);
      placed.push([name, offset, tensor.data.byteLength]);
      offset += tensor.data.byteLength;
    }
    timings.copy_in = performance.now() - start;

    start = performance.now();
    for (const [, at, bytes] of placed) wasm.nudge(at, bytes / 4, nudge);
    timings.train = performance.now() - start;

    start = performance.now();
    heap = new Uint8Array(wasm.memory.buffer);
    const updated = new Map(tensors);
    for (const [name, at, bytes] of placed) {
      updated.set(name, { ...tensors.get(name), data: heap.slice(at, at + bytes) });
    }
    timings.copy_out = performance.now() - start;

    start = performance.now();
    const update = encodeSafetensors(updated, metadata);
    timings.encode = performance.now() - start;
    return {
      update,
      sampleCount,
      localSteps: configuration.training?.local_epochs ?? 1,
      timingsMs: timings,
    };
  };
}

/** Copy cost at larger sizes: JS -> Wasm, a pass over every float in Wasm, Wasm -> JS. */
window.benchmarkCopies = (sizesMB, repeats = 5) => {
  const rows = [];
  for (const mb of sizesMB) {
    const bytes = mb * 1024 * 1024;
    const source = new Uint8Array(bytes);
    for (let i = 0; i < bytes; i += 4096) source[i] = i & 0xff;
    ensureCapacity(bytes);
    const samples = { copy_in: [], kernel: [], copy_out: [] };
    for (let r = 0; r < repeats; r++) {
      let start = performance.now();
      new Uint8Array(wasm.memory.buffer).set(source, 0);
      samples.copy_in.push(performance.now() - start);
      start = performance.now();
      wasm.nudge(0, bytes / 4, 0.001);
      samples.kernel.push(performance.now() - start);
      start = performance.now();
      new Uint8Array(wasm.memory.buffer).slice(0, bytes);
      samples.copy_out.push(performance.now() - start);
    }
    const median = (values) => [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];
    const row = { mb };
    for (const [step, values] of Object.entries(samples)) row[`${step}_ms`] = median(values);
    row.copy_in_gb_per_s = bytes / 1e9 / (row.copy_in_ms / 1e3);
    row.copy_out_gb_per_s = bytes / 1e9 / (row.copy_out_ms / 1e3);
    rows.push(row);
  }
  return rows;
};

try {
  const client = Planet9Client.http({
    baseUrl: params.get("api"),
    federationId: params.get("federation"),
    getToken: () => params.get("token"),
    retryDelayMs: 50,
  });
  const samples = params.get("samples");
  const trainer = makeTrainer(Number(params.get("nudge") ?? "0.01"), samples ? Number(samples) : null);
  state.result = await client.participate(trainer, {
    pollMs: Number(params.get("poll") ?? "100"),
    onRound: (record) => log(`round ${record.round}: version ${record.newVersion}`),
  });
  log(`finished: federation ${state.result.federationState}`);
} catch (error) {
  state.error = `${error.name}: ${error.message}`;
  log(state.error);
} finally {
  state.done = true;
}
