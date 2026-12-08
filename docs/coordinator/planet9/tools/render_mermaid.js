// Render .mmd files to SVG and PNG with headless Chromium. Exits non-zero if any file fails to parse.
//
// usage:
//   BROWSER_TOOLS=<dir holding playwright-core as package/ and browsers/> \
//     node render_mermaid.js <mermaid.min.js> <out_dir> <file.mmd>...
//
// mermaid.min.js is the browser bundle, e.g. https://cdn.jsdelivr.net/npm/mermaid@11.4.1/dist/mermaid.min.js
// Set CHROMIUM to a browser binary to skip the lookup under $BROWSER_TOOLS/browsers.
const fs = require('fs');
const path = require('path');

const BT = process.env.BROWSER_TOOLS;
if (!BT) {
  console.error('Set BROWSER_TOOLS to the folder that holds playwright-core (package/) and browsers/.');
  process.exit(2);
}
const { chromium } = require(path.join(BT, 'package'));

function findChromium() {
  if (process.env.CHROMIUM) return process.env.CHROMIUM;
  const browsers = path.join(BT, 'browsers');
  for (const d of fs.readdirSync(browsers)) {
    const exe = path.join(browsers, d, 'chrome-linux', 'headless_shell');
    if (d.startsWith('chromium_headless_shell') && fs.existsSync(exe)) return exe;
  }
  throw new Error('No headless Chromium found under ' + browsers + '. Set CHROMIUM.');
}

(async () => {
  const [mermaidPath, outDir, ...files] = process.argv.slice(2);
  if (!mermaidPath || !outDir || !files.length) {
    console.error('usage: node render_mermaid.js <mermaid.min.js> <out_dir> <file.mmd>...');
    process.exit(2);
  }
  fs.mkdirSync(outDir, { recursive: true });
  const browser = await chromium.launch({ executablePath: findChromium(), args: ['--no-sandbox'] });
  const page = await browser.newPage({ viewport: { width: 1600, height: 1200 }, deviceScaleFactor: 1.5 });
  await page.setContent('<html><body style="margin:0;background:#fff"><div id="out" style="display:inline-block;padding:12px"></div></body></html>');
  await page.addScriptTag({ path: mermaidPath });
  await page.evaluate(() => mermaid.initialize({ startOnLoad: false, theme: 'default', sequence: { useMaxWidth: false } }));
  let failed = 0;
  for (const f of files) {
    const src = fs.readFileSync(f, 'utf8');
    const res = await page.evaluate(async (src) => {
      try {
        await mermaid.parse(src);
        const { svg } = await mermaid.render('d' + Math.random().toString(36).slice(2), src);
        document.getElementById('out').innerHTML = svg;
        return { ok: true, svg };
      } catch (e) {
        return { ok: false, err: String((e && e.message) || e) };
      }
    }, src);
    const base = path.join(outDir, path.basename(f, '.mmd'));
    if (!res.ok) {
      failed++;
      console.log(`FAIL ${f}\n${res.err}`);
      continue;
    }
    fs.writeFileSync(base + '.svg', res.svg);
    await page.locator('#out').screenshot({ path: base + '.png' });
    console.log(`OK   ${f} -> ${base}.png`);
  }
  await browser.close();
  process.exit(failed ? 1 : 0);
})();
