# LLM-BENCH (tps.sh) - local LLM tokens-per-second benchmark harness + dashboard

## What it is
Python 3.12+ CLI (anthropic, typer, rich) in `llm_bench/` plus a React dashboard in `dashboard/`, the public results page in `web/` (Astro, static) and static pages in `docs/`. Public product name tps.sh. GitHub: parsamivehchi/tps.sh (public).

## Current state (as of 2026-10-22)
- Status: Complete.
- Live at tps.sh (Cloudflare Pages project tps-sh); mivehchi.app rewrites /tps to it. Canonical URL (rel=canonical in `web/src/pages/index.astro`) is https://mivehchi.app/tps.
- Corpus: 147 benchmarks, 7 models, $3.95 total cost (date of these figures unknown, unverified 2026-10-22).
- Deploy target is Cloudflare Pages, confirmed 2026-12-22 in the Cloudflare account. README.md line 188 still calls `docs/` a "GitHub Pages site".

## Run, gate, deploy
- Python: `.venv/bin/pip install -r requirements.txt`, then `.venv/bin/python -m llm_bench.cli`.
- Other entry points at repo root: `overnight_run.py`, `generate_comparison_pptx.py`.
- Dashboard: `dashboard/package.json` scripts `dev`, `build` (`tsc -b && vite build`), `lint`; `bun.lock` present. Named URL `https://llmbench.localhost` (portless name `llmbench` in `dashboard/portless.json`, registered in `~/.claude/reference/localhost-registry.json`).
- Deploy: `bash scripts/deploy-site.sh` (Cloudflare Pages project `tps-sh`, manual; merging deploys nothing). It builds `web/`, refuses uncommitted `web/` or `scripts/`, uploads the page at the root AND under `/tps/` (never upload `web/dist` alone: fonts and icon are asked for under `/tps/`), then checks that the live page names the new build (`<meta name="build">`); mivehchi.app/tps only warns, it can lag.
- Page: `cd web && npm ci && npm run build`, then `python3 -m unittest discover -s tests -p 'test_site.py'`. Browser checks: see the top of `web/scripts/check.mjs` (`deploy-site.sh --stage <dir>` plus `wrangler pages dev`, which applies `_headers` and `_redirects`). Local dev: `npm run dev` in `web/`.
- Page figures: `web/src/data/run.json`, made by `npm run data`; share picture: `node scripts/share-picture.mjs`.
- The page must stay free of inline `style=` attributes and external script or style files: `web/scripts/postbuild.mjs` writes a hash-only policy.
- `web/public/styles.css` and the unused fonts stay: copies of the old page cached on mivehchi.app still ask for them.

## Architecture map
- `llm_bench/`: cli, config, models, runner, judge, analysis, hardware, export, reports, prompts.
- `dashboard/`: React + Vite + recharts dashboard; data in `dashboard/public/data/dashboard_data.json`.
- `web/`: the results page. `docs/`: comparison pages and screenshots.

## Invariants
- `.pii-scanignore` exempts the benchmark corpus (`dashboard/public/data/dashboard_data.json`, `llm_bench/prompts/bank/`) because raw LLM outputs contain example emails and IPs used to test regex validators (commit 9e059b3). Do not re-litigate in a public-demo scan; the denylist still applies.

- The page's figures and the answer in its speed part come from run `combined_full` as committed in `88541d0`. `dashboard/public/data/dashboard_data.json` now holds a later run, so do not copy numbers from the working file; `tests/test_site.py` reads the published one with `git show` (needs full history).

## Project conventions
Follow [universal conventions](~/.claude/conventions/universal.md).

## Gotchas
- README.md line 188 still labels `docs/` a "GitHub Pages site"; that label predates the Cloudflare Pages move in commit 59d19f6, so do not read it as the deploy target.

## Where history lives
`git log` (no CHANGELOG or PROGRESS file), README.md.
