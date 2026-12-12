// Fails when the CSP in site/tps/_headers no longer matches the inline <script> blocks of the
// pages (index.html and 404.html), or when a page gains something the policy would block.
// Pages is deployed by hand (site/tps/* at the root and under tps/), so run this before each deploy:
//   node scripts/check-site-headers.mjs
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const dir = join(dirname(fileURLToPath(import.meta.url)), "..", "site", "tps");
const headers = readFileSync(join(dir, "_headers"), "utf8");
const csp = (headers.match(/^ {2}Content-Security-Policy: (.+)$/m) || [])[1];
let failed = 0;
const fail = (m) => { failed++; console.log(`FAIL  ${m}`); };
if (!csp) { fail("no Content-Security-Policy in _headers"); process.exit(1); }

const sha = (t) => `'sha256-${createHash("sha256").update(t, "utf8").digest("base64")}'`;
const built = new Set();
for (const f of ["index.html", "404.html"]) {
  const html = readFileSync(join(dir, f), "utf8");
  for (const m of html.matchAll(/<script(\s[^>]*)?>([\s\S]*?)<\/script>/g)) {
    if (/\ssrc=/.test(m[1] || "")) fail(`${f}: external script ${m[1].trim()} is blocked by script-src`);
    else built.add(sha(m[2]));
  }
  if (/\son[a-z]+\s*=\s*["']/i.test(html)) fail(`${f}: inline event handler attribute is blocked by script-src`);
  for (const m of html.matchAll(/(?:src|href)=["'](https?:)?\/\/([^"'/]+)/g)) {
    if (/\.(woff2?|css|js|png|jpg|svg)(\?|$)/.test(m[0])) fail(`${f}: external asset ${m[0]}`);
  }
}
const allowed = new Set(((csp.match(/script-src ([^;]+)/) || [])[1] || "").split(/\s+/).filter((s) => s.startsWith("'sha256-")));
for (const h of built) if (!allowed.has(h)) fail(`inline script hash ${h} is not in script-src`);
for (const h of allowed) if (!built.has(h)) fail(`script-src lists ${h} but no inline script has that hash`);
console.log(failed ? `${failed} problem(s)` : `ok    CSP covers ${built.size} inline script(s) in index.html and 404.html`);
process.exit(failed ? 1 : 0);
