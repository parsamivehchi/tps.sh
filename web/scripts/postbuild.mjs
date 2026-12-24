// Writes the Pages rules beside the built page: security headers with a hash for every inline script
// and style (no 'self', no 'unsafe-inline'), the build id, cache rules, and the 404 redirects.
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const dist = join(import.meta.dirname, '..', 'dist');
const scripts = new Set(), styles = new Set();
const hash = (body) => `'sha256-${createHash('sha256').update(body, 'utf8').digest('base64')}'`;
for (const file of ['index.html', '404.html']) {
  const html = readFileSync(join(dist, file), 'utf8');
  if (/<script\b[^>]*\ssrc=|<link\b[^>]*rel="stylesheet"/.test(html)) throw new Error(`${file}: a script or style in its own file is refused by the policy`);
  if (/<[a-z][^>]*\s(style|on[a-z]+)="/i.test(html)) throw new Error(`${file}: an inline style or handler attribute is refused by the policy`);
  for (const [, body] of html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/g)) scripts.add(hash(body));
  for (const [, body] of html.matchAll(/<style\b[^>]*>([\s\S]*?)<\/style>/g)) styles.add(hash(body));
}
const csp = [
  "default-src 'none'",
  "connect-src 'self' https://cloudflareinsights.com",
  `script-src ${[...scripts].join(' ')} https://static.cloudflareinsights.com`,
  `style-src ${[...styles].join(' ')}`,
  "font-src 'self'",
  "img-src 'self'",
  "base-uri 'none'",
  "form-action 'none'",
  "frame-ancestors 'none'",
].join('; ');
const headers = `# Made by web/scripts/postbuild.mjs. Pages already sends nosniff and Referrer-Policy.
/*
  Content-Security-Policy: ${csp}
  X-Frame-Options: DENY
  Permissions-Policy: camera=(), microphone=(), geolocation=(), payment=()
  Cross-Origin-Opener-Policy: same-origin
  x-build: ${process.env.BUILD_ID ?? 'dev'}
`;
if (headers.split('\n').some((l) => l.length > 2000)) throw new Error("a _headers line is over Cloudflare's 2000 characters");
writeFileSync(join(dist, '_headers'), headers);
// /404 would otherwise serve the not-found page with status 200. Unknown paths still get a real 404.
writeFileSync(join(dist, '_redirects'), '/404 / 302\n/404.html / 302\n/tps/404 /tps/ 302\n/tps/404.html /tps/ 302\n');
console.log(`postbuild: ${scripts.size} script and ${styles.size} style hashes`);
