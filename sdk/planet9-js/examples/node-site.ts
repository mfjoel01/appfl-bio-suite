/**
 * A site that takes part in a federation from Node, using the SDK exactly as a Planet 9
 * page would. Its "trainer" adds a fixed amount to every float weight, so the coordinator
 * can check the merged model to the last bit of rounding.
 *
 *   node examples/node-site.ts --base-url http://127.0.0.1:8765 --federation fed \
 *        --token TOKEN --nudge 0.01 --sample-count 30
 *
 * Prints the site's run (rounds, versions, timings) as one JSON line.
 */
import { parseArgs } from "node:util";

import {
  decodeSafetensors,
  encodeSafetensors,
  fromFloat32,
  Planet9Client,
  toFloat32,
} from "../src/index.ts";
import type { SiteConfiguration, Tensor, TrainerResult } from "../src/index.ts";

const { values } = parseArgs({
  options: {
    "base-url": { type: "string" },
    federation: { type: "string" },
    token: { type: "string" },
    nudge: { type: "string", default: "0.01" },
    "sample-count": { type: "string" },
    "poll-ms": { type: "string", default: "100" },
  },
});
for (const name of ["base-url", "federation", "token"] as const) {
  if (!values[name]) {
    console.error(`missing --${name}`);
    process.exit(2);
  }
}
const nudge = Number(values.nudge);
const sampleCount = values["sample-count"] ? Number(values["sample-count"]) : null;

async function trainer(model: Uint8Array, configuration: SiteConfiguration): Promise<TrainerResult> {
  let start = performance.now();
  const { tensors, metadata } = decodeSafetensors(model);
  const copyIn = performance.now() - start;
  start = performance.now();
  const updated = new Map<string, Tensor>();
  for (const [name, tensor] of tensors) {
    if (tensor.dtype !== "F32") {
      updated.set(name, tensor);
      continue;
    }
    const weights = toFloat32(tensor);
    for (let i = 0; i < weights.length; i++) weights[i] += nudge;
    updated.set(name, fromFloat32(tensor.shape, weights));
  }
  const train = performance.now() - start;
  start = performance.now();
  const update = encodeSafetensors(updated, metadata);
  const copyOut = performance.now() - start;
  return {
    update,
    sampleCount,
    localSteps: configuration.training?.local_epochs ?? 1,
    timingsMs: { copy_in: copyIn, train, copy_out: copyOut },
  };
}

const client = Planet9Client.http({
  baseUrl: values["base-url"] as string,
  federationId: values.federation as string,
  getToken: () => values.token as string,
  retryDelayMs: 50,
});
const run = await client.participate(trainer, { pollMs: Number(values["poll-ms"]) });
console.log(JSON.stringify(run));
