"""Search rules for the static page. Run: python3 -m unittest discover -s tests -p 'test_site.py'"""
import re
import unittest
from pathlib import Path

PAGE = (Path(__file__).resolve().parent.parent / "site" / "tps" / "index.html").read_text(encoding="utf-8")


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


if __name__ == "__main__":
    unittest.main()
