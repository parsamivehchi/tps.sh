# How tps.sh is built

```
                    ┌─────────────────┐
                    │   Prompt Bank    │
                    │  21 YAML prompts │
                    │  7 categories    │
                    └────────┬────────┘
                             │
                    ┌────────▼────────┐
                    │     Runner      │
              ┌─────┤  Execute against├─────┐
              │     │   all models    │     │
              │     └─────────────────┘     │
      ┌───────▼───────┐           ┌────────▼────────┐
      │    Ollama      │           │  Anthropic API   │
      │  (local)       │           │  (cloud)         │
      └───────┬───────┘           └────────┬────────┘
              │     ┌─────────────────┐     │
              └─────►     Judge       ◄─────┘
                    │ Claude Sonnet   │
                    │ Quality Scoring │
                    └────────┬────────┘
                             │
              ┌──────────────┼──────────────┐
              │              │              │
      ┌───────▼──────┐ ┌────▼─────┐ ┌─────▼──────┐
      │   Reports    │ │Dashboard │ │  Website   │
      │ .docx .pptx  │ │  React   │ │ Chart.js   │
      └──────────────┘ └──────────┘ └────────────┘
```

### Modules

| Module | Path | Purpose |
|--------|------|---------|
| CLI | `llm_bench/cli.py` | Typer CLI with 8 commands |
| Config | `llm_bench/config.py` | Model definitions, categories, constants |
| Prompts | `llm_bench/prompts/` | YAML prompt bank loader |
| Models | `llm_bench/models/` | Ollama + Anthropic adapters |
| Runner | `llm_bench/runner/` | Benchmark executor with metrics |
| Judge | `llm_bench/judge/` | Claude-based quality scoring |
| Analysis | `llm_bench/analysis/` | Rankings and statistical analysis |
| Reports | `llm_bench/reports/` | Word, PPTX, hardware report generators |
| Export | `llm_bench/export/` | Dashboard JSON export |
| Hardware | `llm_bench/hardware/` | GPU/thermal/power monitoring |

The diagram shows the February 26 run: 4 local models and 3 cloud. `llm_bench/config.py` now lists more.

## Generated reports

`data/` and the `.docx` and `.pptx` files in `reports/` are not committed. The commands in [cli.md](cli.md) write them on your machine.

| File | Type | Content |
|------|------|---------|
| `reports/llm_bench_report_combined_full.docx` | Word | Full 7-model benchmark report |
| `reports/llm_bench_presentation_combined_full.pptx` | PPTX | Presentation with charts |
| `reports/model_comparison_20260226.pptx` | PPTX | 11-slide comparison deck |
| `reports/on_premise_llm_guide.docx` | Word | Hardware infrastructure guide |
| `reports/on_premise_llm_infrastructure.pptx` | PPTX | Hardware infrastructure deck |
| `docs/comparison/index.html` | Web | Interactive benchmark comparison |
| `docs/comparison/hardware.html` | Web | Hardware comparison + calculators |
| `dashboard/dist/` | React | Full dashboard with Recharts |

## Project structure

```
tps.sh/
├── llm_bench/               # Python package
│   ├── cli.py               # Typer CLI (8 commands)
│   ├── config.py             # Models, categories, constants
│   ├── models/               # Ollama + Anthropic adapters
│   ├── prompts/bank/         # 7 YAML prompt files (21 prompts)
│   ├── runner/               # Benchmark executor + metrics
│   ├── judge/                # Quality scoring via Claude Sonnet
│   ├── analysis/             # Rankings + statistical analysis
│   ├── reports/              # Word, PPTX, hardware report generators
│   ├── export/               # Dashboard JSON export
│   └── hardware/             # GPU/thermal/power monitoring
├── dashboard/                # React + Vite + Recharts dashboard
├── docs/comparison/          # Comparison pages (Chart.js), open the files locally
│   ├── index.html            # Benchmark results (Phase 1)
│   └── hardware.html         # Hardware guide (Phase 2)
├── data/
│   ├── results/              # Raw benchmark results per run
│   ├── scored/               # Quality-scored results
│   └── exports/              # Dashboard JSON exports
├── reports/                  # Generated .docx and .pptx files
├── web/                      # The results page: Astro, static (Cloudflare Pages)
└── .env                      # Anthropic API key (not committed)
```
