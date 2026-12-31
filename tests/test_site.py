"""Rules for the built page. Build first, then test:
    (cd web && npm ci && npm run build)
    python3 -m unittest discover -s tests -p 'test_site.py'
The browser checks (phone, addresses, behaviour) are in web/scripts/check.mjs."""
import base64
import hashlib
import html
import json
import re
import subprocess
import unittest
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "web" / "dist"
# The commit holding the results file of the run the page publishes (run "combined_full",
# February 26, 2026). Later commits replaced the file with a newer run. Change with a new run.
PUBLISHED = "88541d0"
MODELS = ("Claude Haiku 4.5", "Claude Sonnet 4.6", "Claude Opus 4.6", "qwen3-coder",
          "qwen2.5-coder:14b", "deepseek-r1:14b", "glm-4.7-flash")


def built(name: str) -> str:
    path = DIST / name
    assert path.is_file(), f"{path} is missing: run 'npm run build' in web/"
    return path.read_text(encoding="utf-8")


def text_of(fragment: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", fragment)).split())


@lru_cache(maxsize=None)
def published() -> list:
    shown = subprocess.run(["git", "-C", str(ROOT), "show", f"{PUBLISHED}:dashboard/public/data/dashboard_data.json"],
                           capture_output=True, check=False)
    assert shown.returncode == 0, f"commit {PUBLISHED} is not in this clone: run git fetch --unshallow"
    return json.loads(shown.stdout)["results"]


def mean(values: list) -> float:
    return sum(values) / len(values)


@lru_cache(maxsize=None)
def figures() -> dict:
    """Per model, rounded the way the page prints them."""
    found = {}
    for name in MODELS:
        rows = [r for r in published() if r["model_name"] == name]
        assert len(rows) == 21, name
        scored = [r for r in rows if (r["scores"] or {}).get("weighted")]
        answered = [r for r in rows if r["output_tokens"]]
        empty_scores = {r["scores"]["weighted"] for r in rows if not r["output_tokens"]}
        found[name] = {
            "empty_scores": empty_scores,
            "tps": f"{mean([r['tokens_per_sec'] for r in rows]):.1f}",
            "ttft": f"{mean([r['ttft_ms'] for r in rows]) / 1000:.1f}",
            "q": f"{mean([r['scores']['weighted'] for r in scored]):.2f}",
            "cost": f"{sum(r['cost_usd'] for r in rows):.2f}",
            "empty": len(rows) - len(answered),
            "scored": len(scored),
            "self": sum(bool(r.get("self_bias_flag")) for r in scored),
            "ttft_answered": f"{mean([r['ttft_ms'] for r in answered]) / 1000:.1f}",
        }
    return found


def demo() -> dict:
    rows = [r for r in published()
            if r["model_name"] == "Claude Haiku 4.5" and r["prompt_id"] == "sq_flatten_list"]
    assert len(rows) == 1
    return rows[0]


class PublishedNumbers(unittest.TestCase):
    def setUp(self):
        self.page = built("index.html")

    def test_table_matches_the_published_run(self):
        rows = re.findall(r'<div class="tr (?:cloud|local)" role="row" data-speed="([^"]*)" data-wait="([^"]*)" '
                          r'data-quality="([^"]*)" data-cost="([^"]*)">(.*?)<svg', self.page, re.S)
        self.assertEqual(len(rows), 7)
        seen = {}
        for speed, wait, quality, cost, inner in rows:
            name = text_of(re.search(r"<b>(.*?)</b>", inner).group(1))
            shown = [text_of(c) for c in re.findall(r'<span role="cell"[^>]*>(.*?)</span>', inner, re.S)]
            money = f"${cost}" if float(cost) else "Free"
            self.assertEqual(shown, [speed, f"{wait} s", quality, money], name)
            seen[name] = (speed, wait, quality, cost)
        self.assertEqual(seen, {n: (v["tps"], v["ttft"], v["q"], v["cost"]) for n, v in figures().items()})

    def test_race_runs_every_model_at_its_published_speed(self):
        panes = re.findall(r'<li class="pane done (?:cloud|local)" data-name="([^"]*)" data-tps="([^"]*)" data-ttft="([^"]*)"', self.page)
        self.assertEqual({n: (t, f) for n, t, f in panes},
                         {n: (v["tps"], v["ttft"]) for n, v in figures().items()})
        self.assertEqual(len(panes), 7)

    def test_race_types_a_real_answer(self):
        row = demo()
        shown = re.search(r'<pre id="answer"[^>]*>(.*?)</pre>', self.page, re.S).group(1)
        self.assertEqual(html.unescape(shown), row["output"].rstrip())
        self.assertIn(f'data-tokens="{row["output_tokens"]}"', self.page)

    def test_arrives_finished_with_each_models_time(self):
        tokens = demo()["output_tokens"]
        states = [text_of(s) for s in re.findall(r'<p class="state"[^>]*>(.*?)</p>', self.page, re.S)]
        self.assertEqual(states, [f"{tokens} tokens in {tokens / float(figures()[n]['tps']):.1f} s" for n in MODELS])

    def test_honest_notes_sit_with_the_figures(self):
        found = figures()
        glm = found["glm-4.7-flash"]
        self.assertEqual([n for n, v in found.items() if v["empty"]], ["glm-4.7-flash"])
        notes = {k: text_of(v) for k, v in re.findall(r'<p data-note="(\w+)">(.*?)</p>', self.page, re.S)}
        self.assertEqual(set(notes), {"speed", "wait", "quality", "cost"})
        self.assertIn(f"counts {glm['empty']} empty answers as zero", notes["speed"])
        self.assertIn(f"averaged {glm['ttft_answered']} s", notes["wait"])
        self_judged = f"{sum(v['self'] for v in found.values())} of the {sum(v['scored'] for v in found.values())} scored answers"
        self.assertIn(self_judged, notes["quality"])
        words = text_of(self.page)
        # Zero for speed and wait only: the judge still scored each empty answer.
        self.assertEqual(len(glm["empty_scores"]), 1)
        score = f"{next(iter(glm['empty_scores'])):.1f}"
        self.assertIn(f"empty answers, each scored {score}.", notes["quality"])
        self.assertIn(f"{self_judged}. That may favour the cloud models", words)
        self.assertIn(f"nothing on {glm['empty']} of 21 prompts. Those count as zero for speed and wait, "
                      f"and the judge gave each {score} out of 10.", words)
        self.assertIn("February 26, 2026", words)

    def test_drawn_counts_are_the_published_ones(self):
        found = figures()
        dots = re.findall(r'<circle class="(self|other)"', self.page)
        self.assertEqual((dots.count("self"), len(dots)),
                         (sum(v["self"] for v in found.values()), sum(v["scored"] for v in found.values())))
        squares = re.findall(r'<rect class="(none|some)"', self.page)
        self.assertEqual((squares.count("none"), len(squares)), (found["glm-4.7-flash"]["empty"], 21))
        kinds = {}
        for row in published():
            kinds.setdefault(row["category"], set()).add(row["prompt_id"])
        each = {len(v) for v in kinds.values()}
        self.assertEqual(len(each), 1)
        self.assertIn(f"{each.pop()} prompts each", text_of(self.page))

    def test_cost_is_the_dollar_total_of_the_calls(self):
        run = sum(r["cost_usd"] for r in published())
        judging = sum(r.get("judge_input_tokens", 0) * 3 + r.get("judge_output_tokens", 0) * 15 for r in published()) / 1e6
        self.assertIn(f"What it cost: ${run + judging:.2f}", text_of(self.page))
        self.assertIn(f"${run:.2f} the cloud calls", text_of(self.page))
        self.assertIn(f"${judging:.2f} the judging", text_of(self.page))

    def test_share_picture_description_says_the_published_speeds(self):
        alt = html.unescape(re.search(r'<meta property="og:image:alt" content="([^"]*)"', self.page).group(1))
        for name, value in figures().items():
            self.assertIn(f"{name} {value['tps']}", alt)


class DesignScale(unittest.TestCase):
    def styles(self, name: str) -> str:
        css = "".join(re.findall(r"<style\b[^>]*>(.*?)</style>", built(name), re.S))
        return re.sub(r"@font-face\{[^}]*\}", "", css)

    def test_three_weights(self):
        for name in ("index.html", "404.html"):
            used = re.findall(r"(?:font-weight:|font:)\s*(\d{3})\b", self.styles(name))
            self.assertLessEqual(set(used), {"400", "500", "600"}, name)

    def test_one_run_is_drawn_one_mark_for_each_test(self):
        drawing = re.search(r'<dt>One run</dt>.*?<svg class="passes"[^>]*>(.*?)</svg>', built("index.html"), re.S)
        self.assertIsNotNone(drawing)
        kinds = re.findall(r'<rect class="(cloud|local)"', drawing.group(1))
        self.assertEqual((kinds.count("cloud"), kinds.count("local")), (3 * 21, 4 * 21))
        self.assertEqual(len(kinds), len(published()))

    def test_padding_and_gaps_are_on_the_4_px_scale(self):
        for name in ("index.html", "404.html"):
            found = re.findall(r"(?<![-\w])((?:padding|gap|row-gap|column-gap)(?:-[a-z-]+)?):([^;}]*)", self.styles(name))
            self.assertTrue(found)
            off = [f"{k}:{v}" for k, v in found
                   if any(float(n) * 16 % 4 for n in re.findall(r"(\d*\.?\d+)rem", v))]
            self.assertEqual(off, [], name)
        # Fluid gaps that land between steps at 1440 wide (3vw is 43.2 px, 1vw is 14.4 px).
        css = self.styles("index.html")
        self.assertNotIn("3vw,3rem)", css)
        self.assertNotIn("1vw,1rem)", css)

    def test_the_owner_s_name_in_the_footer_is_a_full_touch_target(self):
        page = built("index.html")
        self.assertRegex(page, r'<p class="built"[^>]*>Built by <a href="https://mivehchi\.app"')
        self.assertRegex(self.styles("index.html"), r"\.foot \.built a\{[^}]*min-height:2\.75rem")

    def test_the_phone_header_covers_the_safe_area_and_the_dynamic_viewport(self):
        page = built("index.html")
        css = self.styles("index.html")
        self.assertIn("viewport-fit=cover", page)
        self.assertIn("safe-area-inset-top", css)
        self.assertIn("safe-area-inset-bottom", css)
        self.assertIn("100dvh", css)
        self.assertRegex(css, r"\.top a\{[^}]*min-height:2\.75rem")
        self.assertRegex(css, r"\.theme label\{[^}]*width:2\.75rem;height:2\.75rem")


class SearchRules(unittest.TestCase):
    def setUp(self):
        self.page = built("index.html")

    def first(self, pattern: str) -> str:
        found = re.search(pattern, self.page, re.S)
        return html.unescape(found.group(1)) if found else ""

    def test_title_and_description_fit(self):
        self.assertTrue(0 < len(self.first(r"<title>(.*?)</title>")) <= 60)
        description = self.first(r'<meta name="description" content="([^"]*)"')
        self.assertTrue(0 < len(description) <= 154, len(description))
        self.assertRegex(description, r"[.!?]$")

    def test_one_heading_and_one_canonical(self):
        self.assertEqual(len(re.findall(r"<h1\b", self.page)), 1)
        self.assertEqual(self.first(r'<link rel="canonical" href="([^"]*)"'), "https://mivehchi.app/tps")
        self.assertEqual(self.page.count('rel="canonical"'), 1)
        self.assertIn('application/ld+json', self.page)
        self.assertIn('"Dataset"', self.page)
        self.assertIn('<meta name="twitter:title"', self.page)

    def test_links_and_the_places_other_pages_link_to(self):
        for url in ("https://mivehchi.app/battcal/", "https://mivehchi.app/netbar", "https://mivehchi.app/mac-setup/",
                    "https://github.com/parsamivehchi/tps.sh", "https://mivehchi.app"):
            self.assertIn(f'href="{url}"', self.page)
        for anchor in ("speed", "results", "measures", "run"):
            self.assertIn(f'id="{anchor}"', self.page)

    def test_commands_are_the_readme_s(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        blocks = re.findall(r'<code id="(?:install|bench|seven)"[^>]*>(.*?)</code>', self.page, re.S)
        self.assertEqual(len(blocks), 3)
        for block in blocks:
            for line in html.unescape(re.sub(r"<[^>]+>", "", block)).splitlines():
                self.assertIn(line.strip(), readme)

    def test_share_picture(self):
        self.assertEqual(self.first(r'<meta property="og:image" content="([^"]*)"'), "https://tps.sh/og.png")
        data = (DIST / "og.png").read_bytes()
        self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual((int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")), (1200, 630))
        self.assertLess(len(data), 300_000)


class NotFoundPage(unittest.TestCase):
    def setUp(self):
        self.page = built("404.html")

    def test_not_indexed_one_heading_and_a_way_home_without_script(self):
        self.assertIn('<meta name="robots" content="noindex"', self.page)
        self.assertEqual(len(re.findall(r"<h1\b", self.page)), 1)
        self.assertRegex(self.page, r'<a class="go" data-go href="https://mivehchi\.app/tps"[^>]*>Back to tps\.sh</a>')

    def test_its_links_point_at_places_that_exist(self):
        front = built("index.html")
        for anchor in re.findall(r'href="https://mivehchi\.app/tps#([a-z]+)"', self.page):
            self.assertIn(f'id="{anchor}"', front)

    def test_the_toy_is_in_this_page_only_and_small(self):
        scripts = re.findall(r"<script\b[^>]*>(.*?)</script>", self.page, re.S)
        self.assertLess(sum(map(len, scripts)), 15 * 1024)
        self.assertNotIn("page-not-found", built("index.html"))


class WhatPagesServes(unittest.TestCase):
    def test_policy_covers_every_inline_block_and_nothing_looser(self):
        headers = built("_headers")
        policy = re.search(r"Content-Security-Policy: (.*)", headers).group(1)
        self.assertNotIn("unsafe", policy)
        rules = dict(part.split(" ", 1) for part in policy.split("; "))
        self.assertEqual(rules["default-src"], "'none'")
        self.assertNotIn("'self'", rules["script-src"])
        for name in ("index.html", "404.html"):
            page = built(name)
            self.assertNotRegex(page, r"<script\b[^>]*\ssrc=")
            self.assertNotRegex(page, r'<[a-z][^>]*\s(style|on[a-z]+)="')
            for tag, rule in (("script", "script-src"), ("style", "style-src")):
                for body in re.findall(rf"<{tag}\b[^>]*>(.*?)</{tag}>", page, re.S):
                    digest = base64.b64encode(hashlib.sha256(body.encode()).digest()).decode()
                    self.assertIn(f"'sha256-{digest}'", rules[rule], name)
        for header in ("X-Frame-Options: DENY", "X-Content-Type-Options: nosniff",
                       "Referrer-Policy: strict-origin-when-cross-origin", "Permissions-Policy:",
                       "Cross-Origin-Opener-Policy: same-origin", "Strict-Transport-Security:", "x-build:"):
            self.assertIn(header, headers)
        self.assertIn("object-src 'none'", policy)

    def test_every_file_the_pages_ask_for_is_there_under_tps(self):
        for name in ("index.html", "404.html"):
            paths = re.findall(r"""(?:href|src)="(/[^"#?]*)"|url\((/[^)'"]+)\)""", built(name))
            self.assertTrue(paths)
            for pair in paths:
                path = pair[0] or pair[1]
                self.assertTrue(path.startswith("/tps/"), path)
                self.assertTrue((DIST / path[len("/tps/"):]).is_file(), path)

    def test_old_addresses_keep_their_files(self):
        for name in ("og.png", "styles.css", "404.html", "fonts/geist-latin.woff2",
                     "fonts/geist-mono-latin.woff2", "fonts/OFL-Geist.txt",
                     "robots.txt", "sitemap.xml", "llms.txt", "llms-full.txt",
                     ".well-known/security.txt"):
            self.assertTrue((DIST / name).is_file(), name)
        self.assertIn("/404 / 302", built("_redirects"))
        robots = built("robots.txt")
        self.assertIn("Sitemap: https://tps.sh/sitemap.xml", robots)
        self.assertIn("GPTBot", robots)
        self.assertIn("ClaudeBot", robots)
        self.assertIn("https://mivehchi.app/tps", built("sitemap.xml"))
        self.assertNotIn("https://tps.sh/</loc>", built("sitemap.xml"))
        security = built(".well-known/security.txt")
        self.assertIn("Contact: https://mivehchi.app/contact", security)
        self.assertIn("Canonical: https://tps.sh/.well-known/security.txt", security)
        self.assertTrue(built("llms.txt").startswith("# tps.sh"))
        self.assertIn("169.7", built("llms-full.txt"))

    def test_the_build_names_itself(self):
        meta = re.search(r'<meta name="build" content="([^"]+)"', built("index.html")).group(1)
        self.assertIn(f"x-build: {meta}\n", built("_headers"))


if __name__ == "__main__":
    unittest.main()
