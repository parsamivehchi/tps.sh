#!/usr/bin/env node
// Phone, size and address checks of the built page, on a server that applies the Pages rules:
//   bash scripts/deploy-site.sh --stage /some/empty/dir
//   npx wrangler@4 pages dev /some/empty/dir --port 8791
//   node web/scripts/check.mjs http://127.0.0.1:8791
// No dependency: a headless shell from Playwright's cache (or PHONE_CHECK_BROWSER), over the
// DevTools protocol. The browser driver is the one mivehchi.app uses, copied.
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { join } from 'node:path';
import { gzipSync } from 'node:zlib';

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function findBrowser() {
  if (process.env.PHONE_CHECK_BROWSER) return process.env.PHONE_CHECK_BROWSER;
  const cache = process.env.PLAYWRIGHT_BROWSERS_PATH || join(homedir(), process.platform === 'darwin' ? 'Library/Caches/ms-playwright' : '.cache/ms-playwright');
  const builds = readdirSync(cache).filter((d) => /^chromium_headless_shell-\d+$/.test(d)).sort((a, b) => b.split('-')[1] - a.split('-')[1]);
  for (const b of builds) for (const dir of readdirSync(join(cache, b))) {
    const exe = join(cache, b, dir, 'chrome-headless-shell');
    if (existsSync(exe)) return exe;
  }
  throw new Error('no headless browser: npx playwright install chromium-headless-shell');
}

async function open(font = 16) {
  const profile = mkdtempSync(join(tmpdir(), 'tps-check-'));
  const browser = spawn(findBrowser(), ['--headless', '--remote-debugging-port=0', `--user-data-dir=${profile}`,
    `--blink-settings=defaultFontSize=${font}`, 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] });
  let log = '';
  let ws;
  browser.stderr.on('data', (d) => (log += d));
  const close = async () => {
    const gone = browser.exitCode === null && new Promise((r) => browser.once('exit', r));
    browser.kill();
    await Promise.race([gone, sleep(3000)]);
    if (browser.exitCode === null && browser.signalCode === null) browser.kill('SIGKILL');
    ws?.close();
    browser.stderr.destroy();
    rmSync(profile, { recursive: true, force: true, maxRetries: 3 });
  };
  // A thrown error must not leave the browser behind.
  process.once('exit', () => browser.kill('SIGKILL'));
  for (const s of ['SIGINT', 'SIGTERM', 'SIGHUP']) process.once(s, () => close().finally(() => process.exit(1)));
  while (!/ws:\/\/([^/\s]+)\//.test(log)) await sleep(50);
  const host = log.match(/ws:\/\/([^/\s]+)\//)[1];
  const targets = await (await fetch(`http://${host}/json/list`)).json();
  ws = new WebSocket(targets.find((t) => t.type === 'page').webSocketDebuggerUrl);
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  let id = 0;
  const pending = new Map();
  const errors = [];
  ws.onmessage = ({ data }) => {
    const m = JSON.parse(data);
    if (m.method === 'Runtime.exceptionThrown') errors.push(m.params.exceptionDetails.exception?.description?.split('\n')[0] ?? m.params.exceptionDetails.text);
    if (m.method === 'Log.entryAdded' && m.params.entry.level === 'error') errors.push(`${m.params.entry.text} ${m.params.entry.url ?? ''}`);
    if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') errors.push(m.params.args.map((a) => a.value ?? a.description).join(' '));
    const w = pending.get(m.id);
    if (!w) return;
    pending.delete(m.id);
    if (m.error) w[1](new Error(m.error.message));
    else w[0](m.result);
  };
  const send = (method, params = {}) => new Promise((res, rej) => {
    const late = setTimeout(() => rej(new Error(method + ' did not answer')), 90_000);
    pending.set(++id, [(v) => (clearTimeout(late), res(v)), (e) => (clearTimeout(late), rej(e))]);
    ws.send(JSON.stringify({ id, method, params }));
  });
  const run = async (expression) => {
    const { result, exceptionDetails } = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
    return result.value;
  };
  async function visit(url, width, { touch = true, scheme = 'light', height = 844, still = false, script = true } = {}) {
    await send('Emulation.setScriptExecutionDisabled', { value: !script });
    await send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: touch });
    await send('Emulation.setTouchEmulationEnabled', { enabled: touch });
    await send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: scheme }, { name: 'prefers-reduced-motion', value: still ? 'reduce' : 'no-preference' }] });
    await send('Page.navigate', { url });
    await sleep(200);
    for (let n = 0; n < 100 && !(await run(`document.readyState === 'complete'`).catch(() => false)); n++) await sleep(100);
    await sleep(150);
  }
  await send('Runtime.enable');
  await send('Log.enable');
  await send('Page.enable');
  await send('Page.addScriptToEvaluateOnNewDocument', { source: `
    window.__m = { cls: 0, lcp: 0, csp: [] };
    addEventListener('securitypolicyviolation', (e) => __m.csp.push(e.violatedDirective + ' ' + (e.blockedURI || e.sample)));
    new PerformanceObserver((l) => { for (const e of l.getEntries()) if (!e.hadRecentInput) __m.cls += e.value; }).observe({ type: 'layout-shift', buffered: true });
    new PerformanceObserver((l) => { for (const e of l.getEntries()) __m.lcp = e.startTime; }).observe({ type: 'largest-contentful-paint', buffered: true });
  ` });
  return { send, run, visit, close, errors };
}

const overflow = `(() => {
  const width = document.documentElement.clientWidth, scroll = document.documentElement.scrollWidth, out = [];
  for (const e of document.querySelectorAll('body *')) {
    const r = e.getBoundingClientRect();
    if (!r.width || r.right <= width + 0.5 || e.closest('svg') !== null && e.tagName !== 'svg') continue;
    let inside = false;
    for (let p = e.parentElement; p && p !== document.body; p = p.parentElement)
      if (getComputedStyle(p).overflowX !== 'visible') { inside = true; break; }
    if (!inside) out.push(e.tagName.toLowerCase() + '.' + e.className + ' ends at ' + Math.round(r.right));
  }
  return scroll > width || out.length ? ['page is ' + scroll + ' px wide in ' + width, ...out.slice(0, 6)].join('; ') : null;
})()`;

const short = `[...document.querySelectorAll('a[href], button, summary, input:not([type=hidden]), textarea')]
  .filter((e) => e.getClientRects().length && getComputedStyle(e).visibility !== 'hidden')
  .filter((e) => !(e.tagName === 'A' && getComputedStyle(e).display === 'inline' && e.parentElement.closest('p, li, dd')))
  .map((e) => {
    const r = e.getBoundingClientRect();
    const name = (e.getAttribute('aria-label') || e.textContent || e.name || e.type || '').trim().slice(0, 30);
    return r.height < 43.9 ? '"' + name + '" is ' + Math.round(r.width) + ' x ' + Math.round(r.height) : null;
  }).filter(Boolean)`;

const tiny = `[...document.querySelectorAll('body *')]
  .filter((e) => e.getClientRects().length && parseFloat(getComputedStyle(e).fontSize) < 13 && !e.closest('.vh'))
  .filter((e) => [...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim()))
  .map((e) => '"' + e.textContent.trim().slice(0, 24) + '" is ' + parseFloat(getComputedStyle(e).fontSize) + ' px text')`;

// A model's name breaks only between words, and nothing in its pane lies over anything else.
const names = `(() => {
  const out = [];
  for (const pane of document.querySelectorAll('.pane[data-tps]')) {
    const h = pane.querySelector('h2'), text = h.firstChild;
    for (const w of text.textContent.matchAll(/[^\\s-]+-?/g)) {
      const r = document.createRange();
      r.setStart(text, w.index); r.setEnd(text, w.index + w[0].length);
      if (r.getClientRects().length > 1) { out.push('"' + w[0] + '" is broken'); break; }
    }
    const boxes = [...pane.children].filter((e) => getComputedStyle(e).visibility !== 'hidden' && e.getClientRects().length)
      .map((e) => [e.className.baseVal ?? e.className, e.getBoundingClientRect()]);
    boxes.forEach(([a, x], i) => boxes.slice(i + 1).forEach(([b, y]) => {
      if (Math.min(x.right, y.right) - Math.max(x.left, y.left) > 1 && Math.min(x.bottom, y.bottom) - Math.max(x.top, y.top) > 1) out.push((a || 'h2') + ' lies over ' + (b || 'h2'));
    }));
  }
  return out.length ? [...new Set(out)].slice(0, 5).join('; ') : null;
})()`;

// The race's own behaviour, driven the way a reader drives it. Returns what is wrong, or [].
const behaves = `(async () => {
  const bad = [], wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const $ = (s) => document.querySelector(s);
  const state = () => [...document.querySelectorAll('.pane[data-tps] .state')].map((e) => e.textContent);
  const set = (v) => { $('#clock').value = v; $('#clock').dispatchEvent(new Event('input', { bubbles: true })); };
  set(5);
  if (state()[0] !== '355 tokens in 2.1 s' || state()[6] !== '51 of 355 tokens') bad.push('at 5 s: ' + state().join(' | '));
  set(0);
  if ($('.pane .out code').textContent !== '_') bad.push('more than the cursor at 0 s');
  if ($('.play span').textContent !== 'Play') bad.push('button at 0 s says ' + $('.play span').textContent);
  $('.play').click(); await wait(600);
  if (!(Number($('#clock').value) > 0.3) || $('.play span').textContent !== 'Pause') bad.push('play does not run');
  $('.play').click(); const held = $('#clock').value; await wait(300);
  if ($('#clock').value !== held) bad.push('pause does not hold');
  set($('#clock').max);
  if ($('.play span').textContent !== 'Replay') bad.push('no replay at the end');
  if (state().some((s) => !s.startsWith('355 tokens in'))) bad.push('not all finished at the end');
  const slowest = () => Math.max(...state().map((s) => parseFloat(s.split(' in ')[1]))).toFixed(1);
  if ($('.time b').textContent !== slowest() || $('.scale .end').textContent !== slowest()) bad.push('clock ' + $('.time b').textContent + ', slowest pane ' + slowest());
  const heights = () => [...document.querySelectorAll('.pane[data-tps]')].map((e) => Math.round(e.getBoundingClientRect().height)).join();
  const still = (label) => {
    const seen = new Set();
    for (const v of [0, 1, 5, 40, $('#clock').max]) { set(v); seen.add(heights()); }
    if (seen.size > 1) bad.push('pane heights move ' + label + ': ' + [...seen].join(' / '));
  };
  still('in the race');
  $('#waits').click();
  if (Number($('#clock').max) < 94) bad.push('with waits the race ends at ' + $('#clock').max);
  set($('#clock').max);
  if (state().some((s) => !s.startsWith('355 tokens in'))) bad.push('not all finished at the end with waits');
  if ($('.time b').textContent !== slowest()) bad.push('with waits clock ' + $('.time b').textContent + ', slowest pane ' + slowest());
  still('with waits');
  set(60);
  if (!state()[5].startsWith('first word in 10.2')) bad.push('deepseek at 60 s with waits: ' + state()[5]);
  set(0); $('.play').click(); await wait(1000);
  if (!(Number($('#clock').value) > 2.5)) bad.push('with waits the race does not play at 4x: ' + $('#clock').value + ' s after 1 s');
  $('.play').click();
  $('#waits').click();
  const order = () => [...document.querySelectorAll('.rows .who b')].map((b) => b.textContent.split(/[- :]/)[0] + b.textContent.slice(-3)).join();
  const first = () => $('.rows .who b').textContent;
  const want = { wait: 'Claude Haiku 4.5', quality: 'Claude Opus 4.6', cost: 'qwen3-coder', speed: 'Claude Haiku 4.5' };
  for (const [by, name] of Object.entries(want)) {
    $('input[name=by][value=' + by + ']').click();
    if (first() !== name) bad.push('by ' + by + ' first is ' + first());
    if ([...document.querySelectorAll('[data-note]')].filter((n) => !n.hidden).map((n) => n.dataset.note).join() !== by) bad.push('note for ' + by);
  }
  const pick = (v) => $('input[name=theme][value=' + v + ']').click();
  const theme = () => document.documentElement.dataset.theme + ',' + localStorage.getItem('pm-theme');
  pick('dark'); const d = theme(); pick('light'); const l = theme(); pick('system');
  if (d !== 'dark,dark' || l !== 'light,light' || localStorage.getItem('pm-theme') !== null) bad.push('theme: ' + [d, l].join(' / '));
  return bad;
})()`;

const [base = 'http://127.0.0.1:8791'] = process.argv.slice(2);
const issues = new Set();
const bad = (where, msg) => msg && issues.add(`${where}: ${msg}`);

// Every address that answered before the move still answers the same way.
for (const [path, status, to] of [
  ['/', 200], ['/tps', 308, '/tps/'], ['/tps/', 200], ['/og.png', 200], ['/tps/og.png', 200], ['/tps/styles.css', 200],
  ['/tps/fonts/geist-latin.woff2', 200], ['/tps/fonts/geist-mono-latin.woff2', 200], ['/tps/fonts/space-grotesk-latin.woff2', 200],
  ['/tps/icon.svg', 200], ['/robots.txt', 200], ['/sitemap.xml', 200], ['/llms.txt', 200], ['/llms-full.txt', 200],
  ['/.well-known/security.txt', 200], ['/nope', 404], ['/tps/nope', 404], ['/404', 302, '/'], ['/tps/404', 302, '/tps/'],
]) {
  const res = await fetch(new URL(path, base), { redirect: 'manual' });
  const where = res.headers.get('location');
  if (res.status !== status || (to && new URL(where, base).pathname !== to)) bad(path, `answers ${res.status} ${where ?? ''}, expected ${status} ${to ?? ''}`);
  if (status === 200 && !path.includes('.')) {
    for (const h of ['content-security-policy', 'x-frame-options', 'x-content-type-options', 'referrer-policy', 'permissions-policy', 'cross-origin-opener-policy', 'strict-transport-security', 'x-build'])
      if (!res.headers.get(h)) bad(path, `no ${h} header`);
    const csp = res.headers.get('content-security-policy') ?? '';
    if (/unsafe|script-src[^;]*'self'/.test(csp)) bad(path, 'the content policy is looser than before');
  }
}

let page = await open();
const table = [];
try {
  for (const path of ['/', '/tps/', '/tps/nope']) {
    for (const width of [160, 240, 320, 360, 390, 640, 768, 820, 1024, 1440, 2560]) {
      const touch = width < 1024;
      for (const [script, still] of [[true, false], [false, false]]) {
        const at = `${path} ${width}${script ? '' : ' no script'}`;
        await page.visit(new URL(path, base).href, width, { touch, script, still });
        bad(at, await page.run(overflow));
        if (width === 320 || width === 390) bad(at, await page.run(`(() => {
          const items = [...document.querySelectorAll('.top a, .theme label')].filter((e) => e.getClientRects().length);
          const tops = items.map((e) => Math.round(e.getBoundingClientRect().top));
          const short = items.filter((e) => e.getBoundingClientRect().height < 43.9 || e.getBoundingClientRect().width < 43.9);
          if (short.length) return 'header control under 44 px: ' + short.map((e) => (e.textContent || e.className).trim().slice(0, 20)).join(', ');
          return Math.max(...tops) - Math.min(...tops) > 8 ? 'the header wraps' : null;
        })()`));
        if (width >= 320 && width <= 820) for (const m of await page.run(short)) bad(at, m);
        for (const m of await page.run(tiny)) bad(at, m);
        if (!script) bad(at, await page.run(`[...document.querySelectorAll('.notes b')].some((b) => b.getClientRects().length && b.textContent.startsWith('Shorter')) ? 'a note says shorter is better over the speed bars' : null`));
      }
    }
  }
  for (const [width, scheme] of [[390, 'light'], [1440, 'dark']]) {
    const url = new URL('/tps/', base).href;
    const at = `${width} ${scheme}`;
    page.errors.length = 0;
    await page.visit(url, width, { scheme, touch: width < 1024, height: width < 1024 ? 844 : 900 });
    await sleep(2500);
    const m = await page.run('__m');
    table.push({ width, lcp: Math.round(m.lcp), cls: Math.round(m.cls * 1000) / 1000 });
    if (m.lcp > 2000) bad(at, `largest paint ${Math.round(m.lcp)} ms`);
    if (m.cls > 0.05) bad(at, `layout shift ${m.cls.toFixed(3)}`);
    for (const x of await page.run(behaves)) bad(at, x);
    for (const c of (await page.run('__m')).csp) bad(at, `content policy refused ${c}`);
    for (const e of page.errors) if (!/cloudflareinsights/.test(e)) bad(at, `console: ${e.slice(0, 200)}`);
    // Reduced motion: the finished state, and nothing moving.
    await page.visit(url, width, { scheme, still: true });
    await sleep(500);
    bad(at, await page.run(`document.querySelectorAll('.pane.done').length === 7 && document.querySelector('.play span').textContent === 'Replay' ? null : 'reduced motion is not the finished state'`));
  }
  // On a phone all seven speeds are on the first screen, also in the 664 px Safari leaves with its bars.
  await page.visit(new URL('/tps/', base).href, 390, { height: 664 });
  bad('390x664', await page.run(`(() => { const y = Math.round([...document.querySelectorAll('.meter')][6].getBoundingClientRect().bottom + scrollY); return y > innerHeight ? 'the seventh meter ends at ' + y + ' of ' + innerHeight : null; })()`));
  for (const width of [320, 360]) {
    await page.visit(new URL('/tps/', base).href, width);
    for (const x of await page.run(behaves)) bad(width, x);
  }
  await page.close();
  page = await open(32);
  for (const width of [320, 390, 768, 1440]) {
    // As it loads, finished, finished with the waits, and early in the race with the waits.
    for (const [still, then, label] of [[false, '', 'loading'], [true, '', 'finished'], [true, `document.querySelector('#waits').click()`, 'finished, waits'], [true, `document.querySelector('#waits').click(); const c = document.querySelector('#clock'); c.value = 1; c.dispatchEvent(new Event('input'))`, 'waiting']]) {
      await page.visit(new URL('/tps/', base).href, width, { touch: width < 1024, still });
      if (then) await page.run(`{ ${then} }`);
      const at = `${width} at 200% text, ${label}`;
      bad(at, await page.run(overflow));
      bad(at, await page.run(names));
    }
    await page.visit(new URL('/tps/nope', base).href, width, { touch: width < 1024 });
    bad(`404 ${width} at 200% text`, await page.run(overflow));
  }
} finally {
  await page.close();
}

// The 404: status, the asked address as text, keys, the command line, reduced motion, no script.
// Its script is in that page only.
async function lost() {
  const nope = new URL('/tps/%3Cimg%20src=x%20onerror=alert(1)%3E', base).href;
  const res = await fetch(nope);
  const body = await res.text();
  if (res.status !== 404) bad('404', `answers ${res.status}`);
  if (!/<meta name="robots" content="noindex/.test(body)) bad('404', 'no noindex');
  if (/onerror|alert\(1\)|%3Cimg/.test(body)) bad('404', 'the asked address is in the answer');
  if ((await (await fetch(new URL('/tps/', base))).text()).includes('page-not-found')) bad('weight', 'the 404 toy is in the front page');
  const own = [...body.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/g)].map((m) => m[1]).join('').length;
  if (own > 15 * 1024) bad('404', `${own} bytes of script, limit 15 KB`);
  const view = await open();
  const key = async (name, code, text) => {
    for (const type of ['keyDown', 'keyUp']) await view.send('Input.dispatchKeyEvent', { type, key: name, code: name, windowsVirtualKeyCode: code, ...(text && type === 'keyDown' ? { text } : {}) });
  };
  const tabTo = async (sel) => {
    for (let i = 0; i < 30; i++) {
      await key('Tab', 9);
      if (await view.run(`document.activeElement.matches(${JSON.stringify(sel)})`)) return true;
    }
    bad('404 keys', `Tab never reached ${sel}`);
  };
  const type = async (text) => { await view.send('Input.insertText', { text }); await key('Enter', 13, '\r'); };
  const read = (x) => view.run(x);
  const shots = process.env.SHOTS;
  const shot = async (name) => {
    if (!shots) return;
    mkdirSync(shots, { recursive: true });
    writeFileSync(join(shots, `${name}.png`), Buffer.from((await view.send('Page.captureScreenshot')).data, 'base64'));
  };
  const hold = () => read(`addEventListener('click', (e) => { const a = e.target.closest('a'); if (a) { window.__opened = a.href; e.preventDefault(); } }, true)`);
  try {
    await view.visit(nope, 1440, { touch: false, height: 900 });
    const x = await read(`({ made: document.querySelectorAll('main img').length, log: document.querySelector('.log').textContent })`);
    if (x.made || !x.log.startsWith('GET /tps/%3Cimg')) bad('404', `asked address: ${JSON.stringify(x)}`);
    await hold();
    if (await tabTo('[data-go]')) await key('Enter', 13, '\r');
    if ((await read('window.__opened')) !== 'https://mivehchi.app/tps') bad('404 keys', 'Enter on the way out did not take it');
    if (await tabTo('#cmd')) {
      await type('sudo rm');
      await type('<b>x</b>');
      await type('cd results');
      const y = await read(`({ go: document.querySelector('[data-go]').textContent + ' ' + document.querySelector('[data-go]').getAttribute('href'), log: document.querySelector('.log').textContent, made: document.querySelectorAll('.log b').length })`);
      if (y.go !== 'Open results https://mivehchi.app/tps#results' || !y.log.includes('command not found') || y.made) bad('404 command line', JSON.stringify(y));
      await shot('404-played-1440');
      await read(`window.__opened = ''`);
      await key('Enter', 13, '\r');
      if ((await read('window.__opened')) !== 'https://mivehchi.app/tps#results') bad('404 keys', 'Enter on an empty line did not open results');
    }
    await view.visit(new URL('/tps/results', base).href, 390);
    if ((await read(`document.querySelector('[data-lead] a')?.textContent`)) !== 'Results') bad('404', '/tps/results offers nothing');
    await read(`document.querySelector('[data-c="help"]').click()`);
    await shot('404-near-390');
    // A first part that is a built-in object name offers nothing.
    for (const word of ['constructor', '__proto__', 'tps/constructor', 'tps/__proto__']) {
      await view.visit(new URL('/' + word, base).href, 390);
      const z = await read(`[document.querySelector('[data-lead]').textContent, document.querySelectorAll('[data-lead] a').length]`);
      if (z[1] || z[0].includes('Did you mean')) bad('404', `/${word} reads ${JSON.stringify(z)}`);
    }
    await view.visit(nope, 390, { still: true });
    const a = await read(`[document.getAnimations().length, document.querySelector('[data-typed]').textContent]`);
    await sleep(1700);
    if (a[0] || (await read(`document.querySelector('[data-typed]').textContent`)) !== a[1]) bad('404', 'it moves with reduced motion');
    // With script off no frame resolves in the page, so the address is opened by hand.
    await view.send('Emulation.setScriptExecutionDisabled', { value: true });
    await view.send('Page.navigate', { url: nope });
    await sleep(900);
    await shot('404-noscript-390');
    const s = await read(`({ go: document.querySelector('[data-go]').getClientRects().length, input: document.querySelector('#cmd').getClientRects().length })`);
    if (!s.go || s.input) bad('404 no script', JSON.stringify(s));
    await view.send('Emulation.setScriptExecutionDisabled', { value: false });
    for (const [width, scheme] of [[320, 'light'], [390, 'light'], [390, 'dark'], [1440, 'light'], [1440, 'dark']]) {
      view.errors.length = 0;
      await view.visit(nope, width, { scheme, touch: width < 1024, height: width < 1024 ? 844 : 900 });
      await shot(`404-${width}-${scheme}`);
      for (const c of (await view.run('__m')).csp) bad(`404 ${width}`, `content policy refused ${c}`);
      for (const e of view.errors) if (!/cloudflareinsights|status of 404/.test(e)) bad(`404 ${width}`, `console: ${e.slice(0, 200)}`);
    }
  } finally {
    await view.close();
  }
}
await lost();

// Weight, as gzip bytes of what a first visit loads: the page and its two fonts.
const html = Buffer.from(await (await fetch(new URL('/tps/', base))).arrayBuffer());
const script = [...html.toString().matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/g)].map((m) => m[1]).join('');
let first = gzipSync(html).length;
for (const f of ['geist-latin', 'geist-mono-latin', ]) first += (await (await fetch(new URL(`/tps/fonts/${f}.woff2`, base))).arrayBuffer()).byteLength;
first += gzipSync(Buffer.from(await (await fetch(new URL('/tps/icon.svg', base))).arrayBuffer())).length;
const weight = { scriptKB: +(gzipSync(script).length / 1024).toFixed(1), firstLoadKB: +(first / 1024).toFixed(1) };
if (weight.scriptKB > 40) bad('weight', 'script over 40 KB');
if (weight.firstLoadKB > 200) bad('weight', 'first load over 200 KB');

console.table(table);
console.log(weight);
if (!issues.size) console.log('check: pass');
else console.log([...issues].join('\n') + `\ncheck: ${issues.size} faults`);
process.exitCode = issues.size ? 1 : 0;
