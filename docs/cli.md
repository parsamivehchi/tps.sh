# CLI commands

Run from the repo root with the virtual environment active. `python -m llm_bench --help` lists them.

```bash
# Run benchmarks
python -m llm_bench run                              # All models, all categories
python -m llm_bench run -m qwen3-coder               # Single model
python -m llm_bench run -c code_generation            # Single category
python -m llm_bench run --hardware-metrics            # With GPU/thermal capture
python -m llm_bench run --no-cache                    # Skip cached cloud results

# Post-processing
python -m llm_bench judge <run_id>                    # Quality scoring via Claude Sonnet
python -m llm_bench analyze <run_id>                  # Generate analysis + rankings
python -m llm_bench report <run_id>                   # Word + PowerPoint reports
python -m llm_bench export <run_id>                   # Dashboard-ready JSON

# Utilities
python -m llm_bench hardware-report                   # Hardware infrastructure guide
python -m llm_bench cost-estimate                     # Estimate cost for a full run
python -m llm_bench list-runs                         # List all benchmark runs
```

`overnight_run.py` keeps one local model loaded and repeats the prompts for a set number of hours:

```bash
python overnight_run.py                        # 8 hours, qwen3-coder
python overnight_run.py --hours 4
python overnight_run.py --model gemma4:26b
python overnight_run.py --hardware-metrics     # capture GPU and thermal readings
python overnight_run.py --no-optimize          # skip system optimization
```
