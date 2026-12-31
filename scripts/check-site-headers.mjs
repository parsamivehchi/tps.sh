// Fleet gate for tps.sh: `node scripts/check-site-headers.mjs`
// gates.conf runs this with no npm install, so a fresh checkout has no web/dist.
// The check reads the live Pages hosts and, when a local build is present, the
// hash-locked policy in web/dist/_headers.
//
// Live: CSP hashes must cover every inline script and style; Cloudflare may add
// the insights beacon. Required response headers are the ones tps.sh already sends.
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const dist = join(root, 'web', 'dist');
const sha = (t) => `'sha256-${createHash('sha256').update(t, 'utf8').digest('base64')}'`;
let failed = 0;
const fail = (m) => { failed++; console.log(`FAIL  ${m}`); };

const hashesIn = (csp, directive) =>
  new Set(((csp.match(new RegExp(`${directive} ([^;]+)`)) || [])[1] || '')
    .split(/\s+/).filter((s) => s.startsWith("'sha256-")));

function checkHtml(label, html, csp) {
  if (!csp) { fail(`${label}: no Content-Security-Policy`); return; }
  if (csp.includes("'unsafe-inline'") || csp.includes("'unsafe-eval'")) fail(`${label}: CSP is looser than hash-only`);
  if (!/default-src 'none'/.test(csp)) fail(`${label}: default-src is not 'none'`);
  if (/script-src[^;]*'self'/.test(csp)) fail(`${label}: script-src allows 'self'`);
  const scripts = hashesIn(csp, 'script-src');
  const styles = hashesIn(csp, 'style-src');
  if (/\sstyle\s*=\s*["']/i.test(html)) fail(`${label}: inline style attribute is blocked by style-src`);
  if (/\son[a-z]+\s*=\s*["']/i.test(html)) fail(`${label}: inline event handler is blocked by script-src`);
  for (const m of html.matchAll(/<script(\s[^>]*)?>([\s\S]*?)<\/script>/g)) {
    const attrs = m[1] || '';
    if (/\ssrc=/.test(attrs)) {
      if (!/static\.cloudflareinsights\.com/.test(attrs)) fail(`${label}: external script ${attrs.trim()} is blocked by script-src`);
    } else if (!scripts.has(sha(m[2]))) fail(`${label}: inline script hash ${sha(m[2])} is not in script-src`);
  }
  for (const m of html.matchAll(/<style\b[^>]*>([\s\S]*?)<\/style>/g)) {
    if (!styles.has(sha(m[1]))) fail(`${label}: inline style hash ${sha(m[1])} is not in style-src`);
  }
}

function need(headers, name, test, label) {
  const value = headers.get(name);
  if (!value) fail(`${label}: no ${name}`);
  else if (test && !test(value)) fail(`${label}: ${name} is ${value}`);
}

async function checkLive(path, expect) {
  const url = `https://tps.sh${path}`;
  let res;
  try {
    res = await fetch(url, { redirect: 'manual', headers: { 'user-agent': 'tps.sh-header-check' } });
  } catch (err) {
    fail(`${url}: ${err.message}`);
    return;
  }
  if (res.status !== expect) fail(`${url}: status ${res.status}, expected ${expect}`);
  const html = await res.text();
  const csp = res.headers.get('content-security-policy');
  checkHtml(url, html, csp);
  need(res.headers, 'x-frame-options', (v) => v.toUpperCase() === 'DENY', url);
  need(res.headers, 'x-content-type-options', (v) => v.toLowerCase() === 'nosniff', url);
  need(res.headers, 'referrer-policy', (v) => v.toLowerCase() === 'strict-origin-when-cross-origin', url);
  need(res.headers, 'permissions-policy', (v) => /camera=\(\)/.test(v) && /microphone=\(\)/.test(v), url);
  need(res.headers, 'cross-origin-opener-policy', (v) => v.toLowerCase() === 'same-origin', url);
  need(res.headers, 'strict-transport-security', (v) => /max-age=\d+/.test(v), url);
  need(res.headers, 'x-build', null, url);
}

function checkDist() {
  const headersPath = join(dist, '_headers');
  if (!existsSync(headersPath)) return false;
  const headers = readFileSync(headersPath, 'utf8');
  const csp = (headers.match(/Content-Security-Policy: (.+)$/m) || [])[1];
  if (!csp) { fail('web/dist/_headers: no Content-Security-Policy'); return true; }
  for (const file of ['index.html', '404.html']) {
    const path = join(dist, file);
    if (!existsSync(path)) { fail(`web/dist/${file} is missing`); continue; }
    checkHtml(`web/dist/${file}`, readFileSync(path, 'utf8'), csp);
  }
  for (const line of ['X-Frame-Options: DENY', 'Permissions-Policy:', 'Cross-Origin-Opener-Policy: same-origin', 'x-build:']) {
    if (!headers.includes(line)) fail(`web/dist/_headers: no ${line}`);
  }
  return true;
}

const local = checkDist();
await checkLive('/', 200);
await checkLive('/tps/', 200);
await checkLive('/nope', 404);
console.log(failed ? `${failed} problem(s)` : `ok    live headers and script hashes${local ? ', and web/dist/_headers' : ''}`);
process.exit(failed ? 1 : 0);
