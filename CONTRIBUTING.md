# Contributing

Open an issue first for anything larger than a small fix.

1. Set up as in the [README](README.md#run-it).
2. Make your change on a branch.
3. If you touched `site/`, run `python -m unittest discover -s tests -p 'test_site.py'` (needs the full git history).
4. Open a pull request that says what changed and how you checked it.

Published numbers come from a named run. A new number needs its run date, models and hardware.
Do not commit `.env`, API keys, or results that hold private data.

The project is under [PolyForm Noncommercial 1.0.0](LICENSE).
