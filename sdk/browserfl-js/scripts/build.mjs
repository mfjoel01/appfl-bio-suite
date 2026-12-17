// Build browser-ready JavaScript into dist/ by stripping types with Node's own
// module.stripTypeScriptTypes (Node >= 22.13). No compiler or npm install needed.
// Type-checking is separate: `npx -p typescript@5.8.3 tsc -p .` (see README).
//
//   node scripts/build.mjs
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { stripTypeScriptTypes } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const source = join(root, "src");
const out = join(root, "dist");
mkdirSync(out, { recursive: true });

for (const name of readdirSync(source).filter((f) => f.endsWith(".ts")).sort()) {
  const code = readFileSync(join(source, name), "utf8");
  const stripped = stripTypeScriptTypes(code, { mode: "strip" })
    // Relative imports name .ts files for Node; browsers load the built .js files.
    .replace(/(from\s+["']\.{1,2}\/[^"']+)\.ts(["'])/g, "$1.js$2");
  const target = join(out, name.replace(/\.ts$/, ".js"));
  writeFileSync(target, `// Built from src/${name} by scripts/build.mjs. Do not edit.\n${stripped}`);
  console.log(target);
}
