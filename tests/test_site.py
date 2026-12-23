"""Search rules for the static page. Run: python3 -m unittest discover -s tests -p 'test_site.py'"""
import re
import unittest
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


def contrast(a: str, b: str) -> float:
    def luminance(colour: str) -> float:
        channels = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        r, g, b_ = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
        return 0.2126 * r + 0.7152 * g + 0.0722 * b_
    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


class SmallPrint(unittest.TestCase):
    # Selectors whose text is under 18 px and coloured orange or blue on a light surface.
    SMALL = (".wordmark .dot", ".eyebrow", ".slabel", ".bar-id .badge.cloud", ".bar-id .badge.local",
             ".mcard .ic", ".flow-step .n", "tbody td .file", ".license .lk", ".license a")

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
