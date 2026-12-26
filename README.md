<p align="center">
  <a href="https://mivehchi.app/tps"><picture><source media="(prefers-color-scheme: dark) and (min-width: 662px) and (max-width: 767px), (prefers-color-scheme: dark) and (min-width: 934px) and (max-width: 1279px)" srcset="docs/readme/hero-grid-dark.svg"><source media="(prefers-color-scheme: dark) and (min-width: 1280px)" srcset="docs/readme/hero-dark.svg"><source media="(prefers-color-scheme: dark) and (max-width: 600px)" srcset="docs/readme/hero-phone-dark.svg"><source media="(prefers-color-scheme: dark)" srcset="docs/readme/hero-mid-dark.svg"><source media="(max-width: 600px)" srcset="docs/readme/hero-phone-light.svg"><source media="(min-width: 662px) and (max-width: 767px), (min-width: 934px) and (max-width: 1279px)" srcset="docs/readme/hero-grid-light.svg"><source media="(max-width: 1279px)" srcset="docs/readme/hero-mid-light.svg"><img align="top" alt="tps.sh: local models against the Claude API, measured in tokens per second. Fastest local: 48.8 tok/s. Run: February 26, 2026. Machine: M2 Max, 32 GB. Licence: PolyForm NC 1.0.0." src="docs/readme/hero-light.svg"></picture></a>
</p>

tps.sh is a Python harness that runs local [Ollama](https://ollama.com) models and the Claude API on the same 21 coding prompts, then compares tokens per second, time to first token, quality and cost. The results page is at **[mivehchi.app/tps](https://mivehchi.app/tps)** (also served at [tps.sh](https://tps.sh)).

<p align="center">
  <a href="https://mivehchi.app/tps"><picture><source media="(prefers-color-scheme: dark) and (min-width: 662px) and (max-width: 767px), (prefers-color-scheme: dark) and (min-width: 934px) and (max-width: 1279px)" srcset="docs/readme/card-results-grid-dark.svg"><source media="(prefers-color-scheme: dark) and (min-width: 1280px)" srcset="docs/readme/card-results-dark.svg"><source media="(prefers-color-scheme: dark) and (max-width: 600px)" srcset="docs/readme/card-results-phone-dark.svg"><source media="(prefers-color-scheme: dark)" srcset="docs/readme/card-results-mid-dark.svg"><source media="(max-width: 600px)" srcset="docs/readme/card-results-phone-light.svg"><source media="(min-width: 662px) and (max-width: 767px), (min-width: 934px) and (max-width: 1279px)" srcset="docs/readme/card-results-grid-light.svg"><source media="(max-width: 1279px)" srcset="docs/readme/card-results-mid-light.svg"><img align="top" alt="The results: Seven models with their speed, quality and cost. Web page. Open." src="docs/readme/card-results-light.svg"></picture></a><a href="https://mivehchi.app/tps#speed"><picture><source media="(prefers-color-scheme: dark) and (min-width: 662px) and (max-width: 767px), (prefers-color-scheme: dark) and (min-width: 934px) and (max-width: 1279px)" srcset="docs/readme/card-speeds-grid-dark.svg"><source media="(prefers-color-scheme: dark) and (min-width: 1280px)" srcset="docs/readme/card-speeds-dark.svg"><source media="(prefers-color-scheme: dark) and (max-width: 600px)" srcset="docs/readme/card-speeds-phone-dark.svg"><source media="(prefers-color-scheme: dark)" srcset="docs/readme/card-speeds-mid-dark.svg"><source media="(max-width: 600px)" srcset="docs/readme/card-speeds-phone-light.svg"><source media="(min-width: 662px) and (max-width: 767px), (min-width: 934px) and (max-width: 1279px)" srcset="docs/readme/card-speeds-grid-light.svg"><source media="(max-width: 1279px)" srcset="docs/readme/card-speeds-mid-light.svg"><img align="top" alt="The race: one real answer, written at seven measured speeds. Demo. Watch." src="docs/readme/card-speeds-light.svg"></picture></a><a href="#run-it"><picture><source media="(prefers-color-scheme: dark) and (min-width: 662px) and (max-width: 767px), (prefers-color-scheme: dark) and (min-width: 934px) and (max-width: 1279px)" srcset="docs/readme/card-run-grid-dark.svg"><source media="(prefers-color-scheme: dark) and (min-width: 1280px)" srcset="docs/readme/card-run-dark.svg"><source media="(prefers-color-scheme: dark) and (max-width: 600px)" srcset="docs/readme/card-run-phone-dark.svg"><source media="(prefers-color-scheme: dark)" srcset="docs/readme/card-run-mid-dark.svg"><source media="(max-width: 600px)" srcset="docs/readme/card-run-phone-light.svg"><source media="(min-width: 662px) and (max-width: 767px), (min-width: 934px) and (max-width: 1279px)" srcset="docs/readme/card-run-grid-light.svg"><source media="(max-width: 1279px)" srcset="docs/readme/card-run-mid-light.svg"><img align="top" alt="Run it: The same prompts on your own machine. Python 3.12+. Steps." src="docs/readme/card-run-light.svg"></picture></a>
</p>

<p align="center">
  <a href="https://mivehchi.app/tps">Results</a> ·
  <a href="https://mivehchi.app/tps#speed">The race</a> ·
  <a href="#run-it">Run it</a> ·
  <a href="docs/cli.md">CLI</a> ·
  <a href="docs/architecture.md">How it is built</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

<p align="center">
  <a href="https://mivehchi.app/tps"><picture><source media="(prefers-color-scheme: dark) and (min-width: 662px) and (max-width: 767px), (prefers-color-scheme: dark) and (min-width: 934px) and (max-width: 1279px)" srcset="docs/readme/strip-grid-dark.svg"><source media="(prefers-color-scheme: dark) and (min-width: 1280px)" srcset="docs/readme/strip-dark.svg"><source media="(prefers-color-scheme: dark) and (max-width: 600px)" srcset="docs/readme/strip-phone-dark.svg"><source media="(prefers-color-scheme: dark)" srcset="docs/readme/strip-mid-dark.svg"><source media="(max-width: 600px)" srcset="docs/readme/strip-phone-light.svg"><source media="(min-width: 662px) and (max-width: 767px), (min-width: 934px) and (max-width: 1279px)" srcset="docs/readme/strip-grid-light.svg"><source media="(max-width: 1279px)" srcset="docs/readme/strip-mid-light.svg"><img align="top" alt="169.7: tok/s, Claude Haiku 4.5, the fastest of the seven. 48.8: tok/s, qwen3-coder, the fastest local model. 147: tests: 7 models on 21 coding prompts. $3.95: cloud calls and judging; local models cost nothing" src="docs/readme/strip-light.svg"></picture></a>
</p>

## Results

One run on February 26, 2026, on an Apple Silicon M2 Max with 32 GB: 7 models, 21 prompts, 147 tests.

| Model | Type | TPS | TTFT | Avg Time | Quality | Cost |
|-------|------|----:|-----:|---------:|--------:|-----:|
| Claude Haiku 4.5 | Cloud | **169.7** | **0.5s** | **16.6s** | 8.25/10 | $0.28 |
| Claude Sonnet 4.6 | Cloud | 77.7 | 1.0s | 39.9s | 8.59/10 | $0.93 |
| Claude Opus 4.6 | Cloud | 76.6 | 1.8s | 40.4s | **8.65/10** | $1.48 |
| qwen3-coder (30B MoE) | Local | 48.8 | 1.1s | 37.8s | 7.48/10 | Free |
| qwen2.5-coder:14b | Local | 15.6 | 1.5s | 68.2s | 6.64/10 | Free |
| deepseek-r1:14b | Local | 14.6 | 70.2s | 137.0s | 5.89/10 | Free |
| glm-4.7-flash (~9B) | Local | 10.2 | 54.8s | 229.5s | 5.30/10 | Free |

glm-4.7-flash returned nothing on 8 of the 21 prompts. Its averages count those as zero for speed.

The [results file in the dashboard](dashboard/public/data/dashboard_data.json) now holds a later run (April 2026, 8 models). The file behind this table is [the February 26 version](https://github.com/parsamivehchi/tps.sh/blob/88541d0/dashboard/public/data/dashboard_data.json).

<p align="center">
  <a href="https://mivehchi.app/tps"><picture><source media="(prefers-color-scheme: dark) and (min-width: 601px)" srcset="docs/readme/results-dark.svg"><source media="(prefers-color-scheme: dark)" srcset="docs/readme/results-phone-dark.svg"><source media="(max-width: 600px)" srcset="docs/readme/results-phone-light.svg"><img alt="Bar chart from the tps.sh results page, tokens per second in the February 26, 2026 run: Claude Haiku 4.5 169.7, Claude Sonnet 4.6 77.7, Claude Opus 4.6 76.6, qwen3-coder 48.8, qwen2.5-coder:14b 15.6, deepseek-r1:14b 14.6, glm-4.7-flash 10.2" src="docs/readme/results-light.svg"></picture></a>
</p>

## What the run showed

- **Cloud led on quality.** All three Claude models scored 8.25 or higher. Opus (8.65) was barely ahead of Sonnet (8.59), and Sonnet cost 63% as much.
- **Haiku was fastest.** 169.7 tok/s, 3.5 times qwen3-coder, scoring 8.25 against Opus at 8.65 for 19% of the cost.
- **The mixture-of-experts model led locally.** qwen3-coder (30B MoE) ran 3.1 times faster than qwen2.5-coder (14B dense) with about twice the parameters.
- **Total cost was $3.95:** $2.69 for the cloud run and $1.26 for judging. Local models cost nothing per call.

## Run it

You need Python 3.12 or newer. Local models need [Ollama](https://ollama.com); cloud models and quality scoring need an Anthropic API key, and those calls are billed to you.

```bash
git clone https://github.com/parsamivehchi/tps.sh.git
cd tps.sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m llm_bench cost-estimate    # prices a full run, calls nothing
```

Then add your key, start Ollama, pull the models you want and run them:

```bash
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env
ollama serve                         # in its own terminal
ollama pull qwen3-coder:latest
python -m llm_bench run -m qwen3-coder
python -m llm_bench list-runs        # shows the run id
python -m llm_bench judge <run_id>
python -m llm_bench analyze <run_id>
python -m llm_bench report <run_id>
```

`run` with no `-m` now runs every model in [`llm_bench/config.py`](llm_bench/config.py): 12, including five local models added after the February run. For the seven in the table:

```bash
python -m llm_bench run -m qwen3-coder -m qwen2.5-coder:14b -m deepseek-r1:14b -m glm-4.7-flash \
  -m "Claude Haiku 4.5" -m "Claude Sonnet 4.6" -m "Claude Opus 4.6"
```

Your numbers will differ with your hardware, Ollama version and model versions. All commands and options are in [docs/cli.md](docs/cli.md).

## What it measures

Speed (tokens per second and time to first token), total time, dollar cost, and a quality score. Claude Sonnet 4.6 scores each output:

| Criterion | Weight | Description |
|-----------|--------|-------------|
| Correctness | 40% | Does the code work? Is it logically sound? |
| Completeness | 35% | Does it fully address the prompt? |
| Clarity | 25% | Is it well-structured and readable? |

## Prompt categories

| Category | File | Description |
|----------|------|-------------|
| Code Generation | `code_generation.yaml` | Write new code from specifications |
| Debugging & Reasoning | `debugging_reasoning.yaml` | Find and fix bugs, trace logic |
| Refactoring | `refactoring.yaml` | Improve existing code structure |
| Explanation & Teaching | `explanation_teaching.yaml` | Explain concepts clearly |
| Short Quick Tasks | `short_quick.yaml` | Fast utility operations |
| Long Complex Research | `long_complex.yaml` | Deep architecture and research tasks |
| Tool Calling / Agentic | `tool_calling.yaml` | Agentic tool use patterns |

3 prompts per category, 21 in all.

## What it does not do

- It does not give an unbiased quality score. Claude judges Claude: 62 of the 143 scored outputs in the February run. These are flagged in the reports and may favour the cloud models.
- It does not repeat tests. The table is one pass of each prompt per model, so it shows no spread.
- It does not rank models beyond these 21 coding prompts, or hardware beyond the machine you run it on.
- It does not run cloud models other than Claude, or local models other than through Ollama.

## Licence and contributing

[PolyForm Noncommercial 1.0.0](LICENSE): free for personal and other noncommercial use. It is source-available, not an open source licence. For commercial use, [get in touch](https://mivehchi.app/contact). Issues and pull requests: see [CONTRIBUTING.md](CONTRIBUTING.md).

Related: [mac-dev-setup](https://github.com/parsamivehchi/mac-dev-setup), a setup kit for Apple Silicon Macs.
