// Makes web/public/og.png, the 1200x630 picture shown when tps.sh is shared. The figures come from
// web/src/data/run.json, which the page is built from too. Run after they change:
//   CHROME=<path to a Chrome or chrome-headless-shell binary> node scripts/share-picture.mjs
// pngquant, when installed, makes the file smaller.
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const web = fileURLToPath(new URL("../web/", import.meta.url));
const run = JSON.parse(readFileSync(join(web, "src/data/run.json"), "utf8"));
const font = (f) => pathToFileURL(join(web, "public/fonts", f)).href;
const top = Math.max(...run.models.map((m) => Number(m.tps)));
const glm = run.models.find((m) => m.empty);

// Colours are the dark theme of web/src/styles/site.css.
const html = `<!doctype html><meta charset="utf-8"><style>
@font-face{font-family:G;src:url(${font("geist-latin.woff2")});font-weight:100 900}
@font-face{font-family:GM;src:url(${font("geist-mono-latin.woff2")});font-weight:100 900}
*{margin:0;box-sizing:border-box}
body{width:1200px;height:630px;overflow:hidden;padding:30px 56px 0;background:#0d0e11 radial-gradient(900px 500px at 0 0,rgba(242,102,15,.16),transparent 70%);color:#eceae4;font-family:G;-webkit-font-smoothing:antialiased}
header{display:flex;justify-content:space-between;align-items:baseline}
h1{font-size:60px;line-height:1.1;font-weight:550;letter-spacing:-.035em}
.mark{font:600 40px GM}.mark i{font-style:normal;color:#f2660f}
.sub{font:28px GM;color:#989ca5;margin:6px 0 14px}.sub b{font-weight:600}
.row{display:flex;align-items:center;height:60px}
.name{width:340px;font-size:30px;font-weight:550}
.bar{height:22px;border-radius:11px}.cloud .bar{background:#f2660f}.local .bar{background:#5a93cf}
.v{font:600 34px GM;margin-left:18px;letter-spacing:-.03em}
.note{font-size:22px;color:#989ca5;margin-top:10px}
</style>
<header><h1>One answer, seven speeds.</h1><div class="mark">tps<i>.</i>sh</div></header>
<p class="sub">Tokens per second: <b style="color:#ff8a45">Claude API</b> and <b style="color:#8bbcf0">local Ollama</b></p>
${run.models.map((m) => `<div class="row ${m.kind}"><div class="name">${m.name}${m.empty ? "*" : ""}</div><div class="bar" style="width:${((Number(m.tps) / top) * 600).toFixed(1)}px"></div><div class="v">${m.tps}</div></div>`).join("\n")}
<p class="note">One run, ${run.day}, on an M2 Max (32 GB). *${glm.empty} of ${run.prompts} prompts came back empty, counted as zero.</p>`;

const chrome = process.env.CHROME;
if (!chrome) throw new Error("set CHROME to a Chrome or chrome-headless-shell binary");
const tmp = mkdtempSync(join(tmpdir(), "tps-picture-"));
const out = join(web, "public/og.png");
try {
  writeFileSync(join(tmp, "p.html"), html);
  const shot = spawnSync(chrome, ["--headless", "--hide-scrollbars", "--force-device-scale-factor=1", "--window-size=1200,630",
    "--allow-file-access-from-files", `--screenshot=${out}`, pathToFileURL(join(tmp, "p.html")).href], { timeout: 60_000 });
  if (shot.status !== 0) throw new Error(`the browser failed: ${shot.stderr}`);
} finally {
  rmSync(tmp, { recursive: true, force: true });
}
spawnSync("pngquant", ["--force", "--skip-if-larger", "--strip", "--output", out, "256", out]);
console.log(`web/public/og.png ${statSync(out).size} bytes`);
