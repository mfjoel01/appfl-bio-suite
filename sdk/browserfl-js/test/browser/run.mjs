// Open one Chromium page per site and let each take part in the federation through the
// built SDK, then measure JS<->Wasm copies at larger sizes in one of the pages.
//
//   PLAYWRIGHT_MODULE=/path/to/playwright-core CHROMIUM_EXECUTABLE=/path/to/chrome \
//   node test/browser/run.mjs --page http://127.0.0.1:8000/examples/browser/site.html \
//        --api http://127.0.0.1:8765 --federation ID --sites '{"site-1":{"token":"T",
//        "nudge":0.01,"samples":30}}' --benchmark 1,16,64
//
// Prints one JSON object: the browser's version, each site's run, and the copy benchmark.
import { createRequire } from "node:module";
import { parseArgs } from "node:util";

const { values } = parseArgs({
  options: {
    page: { type: "string" },
    api: { type: "string" },
    federation: { type: "string" },
    sites: { type: "string" },
    benchmark: { type: "string", default: "" },
    timeout: { type: "string", default: "300000" },
  },
});
const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_MODULE ?? "playwright-core");
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_EXECUTABLE,
  args: ["--no-sandbox"],
});
const timeout = Number(values.timeout);
try {
  const sites = JSON.parse(values.sites);
  const pages = {};
  const consoleErrors = {};
  for (const [site, options] of Object.entries(sites)) {
    const page = await browser.newPage();
    consoleErrors[site] = [];
    page.on("console", (message) => {
      if (message.type() === "error") consoleErrors[site].push(message.text());
    });
    page.on("pageerror", (error) => consoleErrors[site].push(String(error)));
    const query = new URLSearchParams({
      api: values.api,
      federation: values.federation,
      token: options.token,
      nudge: String(options.nudge),
      samples: String(options.samples ?? ""),
      poll: "50",
    });
    await page.goto(`${values.page}?${query}`);
    pages[site] = page;
  }
  const results = {};
  for (const [site, page] of Object.entries(pages)) {
    await page.waitForFunction(() => window.__browserfl?.done, null, { timeout });
    results[site] = await page.evaluate(() => window.__browserfl);
  }
  const first = Object.values(pages)[0];
  const sizes = values.benchmark ? values.benchmark.split(",").map(Number) : [];
  const benchmark = sizes.length
    ? await first.evaluate((mbs) => window.benchmarkCopies(mbs), sizes)
    : [];
  console.log(
    JSON.stringify({
      browser: `Chromium ${browser.version()}`,
      sites: results,
      consoleErrors,
      benchmark,
    }),
  );
} finally {
  await browser.close();
}
