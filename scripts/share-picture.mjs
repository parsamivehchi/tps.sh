// Makes site/tps/og.png, the 1200x630 picture shown when tps.sh is shared. The bars are read from
// the page itself, so the picture and the page cannot disagree. Run after the figures change:
//   CHROME=<path to a Chrome or chrome-headless-shell binary> node scripts/share-picture.mjs
// pngquant, when installed, makes the file smaller.
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const site = fileURLToPath(new URL("../site/tps/", import.meta.url));
const page = readFileSync(join(site, "index.html"), "utf8");
const font = (f) => pathToFileURL(join(site, "fonts", f)).href;

const rows = [...page.matchAll(/<div class="name">(.*?)<\/div><span class="badge (cloud|local)">[\s\S]*?<span class="bar-val">([\d.]+)<\/span>/g)]
  .map(([, name, kind, tps]) => ({ name: name.replace(/ \(.*\)$/, ""), kind, tps }));
if (rows.length !== 7) throw new Error(`expected 7 bars in index.html, found ${rows.length}`);
const day = (page.match(/benchmark run on (\w+ \d+, \d{4})/) || [])[1];
const empty = (page.match(/returned nothing on (\d+) of the run's (\d+) prompts/) || []).slice(1);
if (!day || empty.length !== 2) throw new Error("the run date or the empty-answer note is missing from index.html");
const top = Math.max(...rows.map((r) => Number(r.tps)));
const starred = (name) => (name.startsWith("glm") ? `${name}*` : name);

// Colours are the light theme of site/tps/styles.css.
const html = `<!doctype html><meta charset="utf-8"><style>
@font-face{font-family:G;src:url(${font("geist-latin.woff2")});font-weight:100 900}
@font-face{font-family:GM;src:url(${font("geist-mono-latin.woff2")});font-weight:100 900}
*{margin:0;box-sizing:border-box}
body{width:1200px;height:630px;overflow:hidden;padding:26px 56px 0;background:#fafaf9;color:#17181c;font-family:G;-webkit-font-smoothing:antialiased}
header{display:flex;justify-content:space-between;align-items:baseline}
h1{font-size:68px;line-height:1.1;font-weight:650;letter-spacing:-.03em}
.mark{font:600 40px GM}.mark i{font-style:normal;color:#e8590c}
.sub{font:30px GM;color:#6b6f76;margin:4px 0 14px}.sub b{font-weight:600}
.row{display:flex;align-items:center;height:60px;border-top:1px solid #e7e5e1}
.name{width:340px;font-size:32px;font-weight:500}
.bar{height:40px}.cloud .bar{background:#e8590c}.local .bar{background:#4a7fb5}
.v{font:600 34px GM;margin-left:16px}
.note{font-size:22px;color:#6b6f76;margin-top:12px}
</style>
<header><h1>How fast is local, really?</h1><div class="mark">tps<i>.</i>sh</div></header>
<p class="sub">Tokens per second: <b style="color:#c2410c">cloud</b> and <b style="color:#3a6894">local</b></p>
${rows.map((r) => `<div class="row ${r.kind}"><div class="name">${starred(r.name)}</div><div class="bar" style="width:${((Number(r.tps) / top) * 600).toFixed(1)}px"></div><div class="v">${r.tps}</div></div>`).join("\n")}
<p class="note">One run, ${day}, on an M2 Max (32GB). *${empty[0]} of ${empty[1]} prompts came back empty, counted as zero.</p>`;

const chrome = process.env.CHROME;
if (!chrome) throw new Error("set CHROME to a Chrome or chrome-headless-shell binary");
const tmp = mkdtempSync(join(tmpdir(), "tps-picture-"));
const out = join(site, "og.png");
try {
  writeFileSync(join(tmp, "p.html"), html);
  const shot = spawnSync(chrome, ["--headless", "--hide-scrollbars", "--force-device-scale-factor=1", "--window-size=1200,630",
    "--allow-file-access-from-files", `--screenshot=${out}`, pathToFileURL(join(tmp, "p.html")).href], { timeout: 60_000 });
  if (shot.status !== 0) throw new Error(`the browser failed: ${shot.stderr}`);
} finally {
  rmSync(tmp, { recursive: true, force: true });
}
spawnSync("pngquant", ["--force", "--skip-if-larger", "--strip", "--output", out, "256", out]);
console.log(`site/tps/og.png ${statSync(out).size} bytes`);
