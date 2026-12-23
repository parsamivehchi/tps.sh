"""Search rules for the static page. Run: python3 -m unittest discover -s tests -p 'test_site.py'"""
import html
import json
import re
import subprocess
import unittest
from functools import lru_cache
from pathlib import Path

SITE = Path(__file__).resolve().parent.parent / "site" / "tps"
PAGE = (SITE / "index.html").read_text(encoding="utf-8")
CSS = (SITE / "styles.css").read_text(encoding="utf-8")
# Both addresses that serve this page, with and without the trailing slash.
OWN_ADDRESSES = {"https://tps.sh", "https://mivehchi.app/tps", "/", "/tps", ""}


def first(pattern: str) -> str:
    found = re.search(pattern, PAGE, re.S)
    return found.group(1).strip() if found else ""


class SearchRules(unittest.TestCase):
    def test_title_fits(self):
        self.assertTrue(0 < len(first(r"<title>(.*?)</title>")) <= 60)

    def test_description_is_whole_sentences_that_fit(self):
        description = first(r'<meta name="description" content="([^"]*)"')
        self.assertTrue(0 < len(description) <= 154, len(description))
        self.assertRegex(description, r"[.!?]$")

    def test_one_heading_and_one_canonical(self):
        self.assertEqual(len(re.findall(r"<h1\b", PAGE)), 1)
        self.assertEqual(first(r'<link rel="canonical" href="([^"]*)"'), "https://mivehchi.app/tps")

    def test_links_to_the_other_tools(self):
        for path in ("battcal/", "netbar", "mac-setup/"):
            self.assertIn(f'href="https://mivehchi.app/{path}"', PAGE)

    def test_no_link_opens_the_page_itself(self):
        hrefs = re.findall(r'<a\b[^>]*\bhref="([^"]*)"', PAGE)
        self.assertEqual([h for h in hrefs if h.rstrip("/") in OWN_ADDRESSES or h == "/"], [])

    def test_header_has_its_own_name_and_says_whose_it_is(self):
        header = first(r'<header class="topbar">(.*?)</header>')
        name = re.search(r'<a class="wordmark" href="#top">(.*?)</a>', header, re.S)
        self.assertIsNotNone(name)
        self.assertEqual(re.sub(r"<[^>]+>", "", name.group(1)), "tps.sh")
        self.assertRegex(header, r'<a class="byline" href="https://mivehchi\.app">by mivehchi\.app</a>')

    def test_numbers_carry_the_day_of_the_run(self):
        # Source: meta.started_at and meta.completed_at of run "combined_full" in
        # dashboard/public/data/dashboard_data.json at commit 88541d0. Change it with a new run.
        self.assertIn("run on February 26, 2026", first(r'<p class="caption">(.*?)</p>'))


# The commit holding the results file of the run the page publishes (run "combined_full",
# February 26, 2026). Later commits replaced the file with a newer run. Change with a new run.
PUBLISHED = "88541d0"
NAMES = {
    "Claude Haiku 4.5": "Claude Haiku 4.5", "Claude Sonnet 4.6": "Claude Sonnet 4.6",
    "Claude Opus 4.6": "Claude Opus 4.6", "qwen3-coder (30B MoE)": "qwen3-coder",
    "qwen2.5-coder:14b": "qwen2.5-coder:14b", "deepseek-r1:14b": "deepseek-r1:14b",
    "glm-4.7-flash (~9B)": "glm-4.7-flash",
}


@lru_cache(maxsize=None)
def published() -> dict:
    root = SITE.parent.parent
    shown = subprocess.run(["git", "-C", str(root), "show", f"{PUBLISHED}:dashboard/public/data/dashboard_data.json"],
                           capture_output=True, check=False)
    assert shown.returncode == 0, f"commit {PUBLISHED} is not in this clone: run git fetch --unshallow"
    return json.loads(shown.stdout)


def figures() -> dict:
    """Per model, rounded the way the page prints them."""
    found = {}
    for shown, name in NAMES.items():
        rows = [r for r in published()["results"] if r["model_name"] == name]
        assert len(rows) == 21, name
        mean = lambda values: sum(values) / len(values)
        cost = sum(r["cost_usd"] for r in rows)
        found[shown] = {
            "tps": f"{mean([r['tokens_per_sec'] for r in rows]):.1f}",
            "ttft": f"{mean([r['ttft_ms'] for r in rows]) / 1000:.1f}",
            "q": f"{mean([r['scores']['weighted'] for r in rows if (r['scores'] or {}).get('weighted')]):.2f}",
            "cost": f"${cost:.2f}" if cost else "Free",
        }
    return found


def seconds(tokens: int, tps: str) -> str:
    value = tokens / float(tps)
    return f"{value:.1f}" if value < 10 else str(int(value + 0.5))


def demo_row() -> dict:
    rows = [r for r in published()["results"]
            if r["model_name"] == "Claude Haiku 4.5" and r["prompt_id"] == "sq_flatten_list"]
    assert len(rows) == 1
    return rows[0]


class PublishedNumbers(unittest.TestCase):
    def test_chart_matches_the_published_run(self):
        rows = re.findall(r'<div class="name">(.*?)</div>.*?<span class="bar-val">(.*?)</span></div>\s*'
                          r'<div class="bar-meta">TTFT <b>(.*?)s</b> \S+ Q <b>(.*?)</b> \S+ <b>(.*?)</b>', PAGE, re.S)
        self.assertEqual({n: {"tps": t, "ttft": f, "q": q, "cost": c} for n, t, f, q, c in rows}, figures())

    def test_the_three_measures_match(self):
        block = first(r'<ul class="measures">(.*?)</ul>')
        best = figures()
        self.assertIn(f"{max(float(v['tps']) for v in best.values())} <small>tok/s", block)
        self.assertIn(f"{min(float(v['ttft']) for v in best.values())} s", block)
        self.assertIn(f"{max(float(v['q']) for v in best.values()):.2f} <small>/ 10", block)
        run = sum(r["cost_usd"] for r in published()["results"])
        self.assertIn(f"${run:.2f} run + $1.26 judging", block)
        self.assertIn(f"${run + 1.26:.2f}", block)

    def test_speed_part_offers_every_model_at_its_published_speed(self):
        selects = re.findall(r"<select\b.*?</select>", PAGE, re.S)
        self.assertEqual(len(selects), 2)
        for select, chosen in zip(selects, ("Claude Haiku 4.5", "glm-4.7-flash (~9B)")):
            options = re.findall(r'<option data-tps="([\d.]+)" data-ttft="([\d.]+)" data-kind="(?:cloud|local)"( selected)?>(.*?)</option>', select)
            self.assertEqual({n: (t, f) for t, f, _, n in options},
                             {n: (v["tps"], v["ttft"]) for n, v in figures().items()})
            self.assertEqual([n for _, _, sel, n in options if sel], [chosen])

    def test_a_menu_the_browser_restores_cannot_disagree_with_its_figures(self):
        # On Back the browser puts the chosen model back after the script has written the
        # figures, and fires no change event.
        menus = re.findall(r"<select\b[^>]*>", PAGE)
        self.assertEqual(len(menus), 2)
        for menu in menus:
            self.assertIn('autocomplete="off"', menu)

    def test_prompts_with_no_answer_are_said_where_the_averages_are_shown(self):
        empty = {}
        for row in published()["results"]:
            if not row["output_tokens"]:
                self.assertGreaterEqual(row["total_time_ms"], 300_000, row["prompt_id"])
                self.assertEqual((row["tokens_per_sec"], row["ttft_ms"]), (0, 0), row["prompt_id"])
                empty[row["model_name"]] = empty.get(row["model_name"], 0) + 1
        self.assertEqual(list(empty), ["glm-4.7-flash"])
        note = first(r'<p class="sub speed-note">(.*?)</p>')
        self.assertIn(f"nothing on {empty['glm-4.7-flash']} of the run's 21 prompts", note)
        self.assertIn("300 seconds", note)
        # Shown with script, without it and in print.
        self.assertNotIn("speed-note", CSS)

    def test_speed_part_types_a_real_answer(self):
        row = demo_row()
        self.assertEqual(html.unescape(first(r'<pre id="answer"[^>]*>(.*?)</pre>')), row["output"].rstrip())
        self.assertIn(f'data-tokens="{row["output_tokens"]}"', PAGE)
        self.assertIn(f"{row['output_tokens']} tokens", first(r'<section class="section" id="speed"[^>]*>(.*?)</section>'))

    def test_without_script_the_speeds_are_a_sentence(self):
        sentence = re.sub(r"<[^>]+>", "", first(r'<p class="speed-static">(.*?)</p>'))
        tokens = demo_row()["output_tokens"]
        for name, value in figures().items():
            short = name.split(" (")[0]
            self.assertIn(f"{seconds(tokens, value['tps'])} s for {short}", sentence)
        self.assertRegex(PAGE, r'<div class="speed-live" hidden>')


def meta(name: str) -> str:
    return html.unescape(first(rf'<meta (?:property|name)="{name}" content="([^"]*)"'))


class SharePicture(unittest.TestCase):
    def test_tags_point_at_a_picture_this_site_serves(self):
        self.assertEqual(meta("og:image"), "https://tps.sh/og.png")
        self.assertEqual((meta("og:image:width"), meta("og:image:height")), ("1200", "630"))
        self.assertEqual(meta("twitter:card"), "summary_large_image")
        self.assertTrue(meta("og:title") and meta("og:description"))

    def test_the_picture_is_1200_by_630_and_small(self):
        data = (SITE / "og.png").read_bytes()
        self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual((int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")), (1200, 630))
        self.assertLess(len(data), 300_000)

    def test_the_description_of_the_picture_says_the_published_speeds(self):
        alt = meta("og:image:alt")
        self.assertIn("February 26, 2026", alt)
        for name, value in figures().items():
            self.assertIn(f"{name.split(' (')[0]} {value['tps']}", alt)
        self.assertIn("8 of 21", alt)


class Shape(unittest.TestCase):
    def test_the_answer_is_not_a_tab_stop_because_it_never_scrolls(self):
        tag = first(r'(<pre id="answer"[^>]*>)')
        self.assertEqual(tag, '<pre id="answer">')

    def test_only_geist_and_geist_mono_served_by_the_page(self):
        faces = re.findall(r"@font-face\s*\{.*?\}", CSS, re.S)
        self.assertEqual({re.search(r"font-family: '([^']+)'", f).group(1) for f in faces}, {"Geist", "Geist Mono"})
        for face in faces:
            self.assertTrue((SITE / re.search(r"url\(([^)]+)\)", face).group(1)).is_file())
        for name in ("JetBrains", "Space Grotesk", "space-grotesk", "jetbrains"):
            for text in (CSS, PAGE, (SITE / "404.html").read_text(encoding="utf-8")):
                self.assertNotIn(name, text)
        self.assertTrue((SITE / "fonts" / "OFL-Geist.txt").is_file())

    def test_no_template_furniture(self):
        for name in ("slabel", "grid3", "mcard", "flow-arrow", "flow-step", "reqs", 'class="req"', 'class="lk"'):
            self.assertNotIn(name, PAGE)
        self.assertNotRegex(CSS, r"border-left: [2-9]px")
        self.assertRegex(CSS, r"--radius: 2px;")
        self.assertEqual(len(re.findall(r"<li>", first(r'<ul class="measures">(.*?)</ul>'))), 3)
        self.assertEqual(len(re.findall(r"<li>", first(r'<ol class="flow">(.*?)</ol>'))), 5)

    def test_categories_fit_a_phone(self):
        table = first(r"<table>(.*?)</table>")
        self.assertEqual(len(re.findall(r'<th scope="col"', table)), 2)
        self.assertEqual(len(re.findall(r'<th scope="row">[^<]+<span class="file">\w+\.yaml</span></th>', table)), 7)
        self.assertNotIn("min-width: 520px", CSS)


def contrast(a: str, b: str) -> float:
    def luminance(colour: str) -> float:
        channels = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        r, g, b_ = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
        return 0.2126 * r + 0.7152 * g + 0.0722 * b_
    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


class SmallPrint(unittest.TestCase):
    # Selectors whose text is under 18 px and coloured orange or blue on a light surface.
    SMALL = (".wordmark .dot", ".eyebrow", ".bar-id .badge.cloud", ".bar-id .badge.local",
             "tbody th .file", ".answer summary::before", ".license a")

    def token(self, name: str) -> str:
        # The first definition is the light one; dark blocks only override.
        light = re.search(r"/\*[^*]*PAGE ACCENT.*?:root \{(.*?)\n\}", CSS, re.S).group(1)
        light += first_block(":root")
        found = re.search(rf"{name}:\s*(#[0-9a-fA-F]{{6}})", light)
        self.assertIsNotNone(found, name)
        return found.group(1)

    def test_text_accents_pass_on_the_light_page(self):
        for name in ("--accent-text", "--local-text"):
            for surface in ("--bg", "--card"):
                self.assertGreaterEqual(contrast(self.token(name), self.token(surface)), 4.5, name)

    def test_small_labels_use_the_text_accents(self):
        for selector in self.SMALL:
            self.assertRegex(first_block(selector), r"(?<![-\w])color: var\(--(accent|local)-text\)", selector)

    def test_bars_keep_the_bright_orange_and_badge_is_12px(self):
        self.assertEqual(self.token("--accent"), "#e8590c")
        self.assertIn("background: var(--accent)", first_block(".bar-fill.cloud"))
        self.assertIn("font-size: 12px", first_block(".bar-id .badge"))


def first_block(selector: str) -> str:
    found = re.search(rf"^{re.escape(selector)} \{{(.*?)\}}", CSS, re.S | re.M)
    return found.group(1) if found else ""


if __name__ == "__main__":
    unittest.main()
