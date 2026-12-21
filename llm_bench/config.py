"""Model definitions, categories, and constants for tps.sh."""

from pathlib import Path
from dataclasses import dataclass

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = DATA_DIR / "results"
SCORED_DIR = DATA_DIR / "scored"
EXPORTS_DIR = DATA_DIR / "exports"
REPORTS_DIR = PROJECT_ROOT / "reports"
PROMPTS_DIR = Path(__file__).parent / "prompts" / "bank"
DASHBOARD_DATA_DIR = PROJECT_ROOT / "dashboard" / "public" / "data"

# Ensure directories exist
for d in [RESULTS_DIR, SCORED_DIR, EXPORTS_DIR, REPORTS_DIR, DASHBOARD_DATA_DIR]:
    d.mkdir(parents=True, exist_ok=True)


@dataclass
class ModelDef:
    name: str            # display name
    model_id: str        # API model ID or Ollama model name
    provider: str        # "ollama" or "anthropic"
    model_type: str      # description like "30B MoE"
    cost_input: float    # $ per 1M input tokens (0 for local)
    cost_output: float   # $ per 1M output tokens (0 for local)
    effort: str | None = None      # output_config.effort; None sends no effort setting
    max_tokens: int | None = None  # overrides DEFAULT_MAX_TOKENS


MODELS: list[ModelDef] = [
    # Existing local models (Phase 1)
    ModelDef("qwen3-coder", "qwen3-coder:latest", "ollama", "30B MoE", 0, 0),
    ModelDef("qwen2.5-coder:14b", "qwen2.5-coder:14b", "ollama", "14B dense", 0, 0),
    ModelDef("deepseek-r1:14b", "deepseek-r1:14b", "ollama", "14B dense", 0, 0),
    ModelDef("glm-4.7-flash", "glm-4.7-flash:latest", "ollama", "~9B dense", 0, 0),
    # New local models (Phase 3 — April 2026)
    ModelDef("qwen2.5-coder:32b", "qwen2.5-coder:32b", "ollama", "32B dense", 0, 0),
    ModelDef("qwen3:32b", "qwen3:32b", "ollama", "32B dense", 0, 0),
    ModelDef("phi4:14b", "phi4:14b", "ollama", "14B dense", 0, 0),
    ModelDef("gemma4:31b", "gemma4:31b", "ollama", "31B", 0, 0),
    ModelDef("gemma4:26b", "gemma4:26b", "ollama", "26B", 0, 0),
    # Cloud models
    ModelDef("Claude Haiku 4.5", "claude-haiku-4-5", "anthropic", "Cloud", 1.0, 5.0),
    ModelDef("Claude Sonnet 4.6", "claude-sonnet-4-6", "anthropic", "Cloud", 3.0, 15.0),
    ModelDef("Claude Opus 4.6", "claude-opus-4-6", "anthropic", "Cloud", 5.0, 25.0),
    # The 5.6 models always think, and thinking counts toward max_tokens. The rows above ran
    # without thinking, so these use the lowest effort and get room for thinking plus the answer.
    ModelDef("Claude Sonnet 5.6", "claude-sonnet-5-6", "anthropic", "Cloud", 2.0, 10.0,
             effort="low", max_tokens=16000),
    ModelDef("Claude Opus 5.6", "claude-opus-5-6", "anthropic", "Cloud", 4.0, 20.0,
             effort="low", max_tokens=16000),
]

MODEL_BY_NAME: dict[str, ModelDef] = {m.name: m for m in MODELS}

CATEGORIES = [
    "code_generation",
    "debugging_reasoning",
    "short_quick",
    "long_complex",
    "refactoring",
    "explanation_teaching",
    "tool_calling",
]

CATEGORY_LABELS = {
    "code_generation": "Code Generation",
    "debugging_reasoning": "Debugging & Reasoning",
    "short_quick": "Short Quick Tasks",
    "long_complex": "Long Complex Research",
    "refactoring": "Refactoring",
    "explanation_teaching": "Explanation & Teaching",
    "tool_calling": "Tool Calling / Agentic",
}

# Judge config. Runs scored before 2026-12-21 used claude-sonnet-4-6; each scored result
# records its own judge_model. Do not compare scores that came from different judges.
JUDGE_MODEL = "claude-sonnet-5-6"
JUDGE_EFFORT = "low"
JUDGE_MAX_TOKENS = 8192  # thinking counts toward this
# Message Batches API price, $ per 1M tokens (half of the $2 / $10 list price)
JUDGE_COST_INPUT = 1.0
JUDGE_COST_OUTPUT = 5.0

# Quality scoring weights
QUALITY_WEIGHTS = {
    "correctness": 0.40,
    "completeness": 0.35,
    "clarity": 0.25,
}

# Ollama config
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MAX_LOADED_MODELS = 1
# Per-request context window. Benchmark prompts are small (<2k tokens), so 16k
# is plenty of headroom. Keeping this low prevents massive KV cache allocation
# that can slow prefill to >5min and cause aiohttp timeouts on 32B models.
OLLAMA_NUM_CTX = 16384
# Keep model loaded in VRAM indefinitely (-1 = never unload).
# Prevents GPU utilization dips from model unload/reload cycles.
OLLAMA_KEEP_ALIVE = -1
# Batch size for prompt processing (prefill). Larger = faster TTFT.
# M1 Max 64GB has plenty of headroom for 2048.
OLLAMA_NUM_BATCH = 2048

# Benchmark defaults
DEFAULT_MAX_TOKENS = 4096
WARMUP_PROMPT = "Hi"
WARMUP_MAX_TOKENS = 8

# Hardware profile (populated at runtime when --hardware-metrics is used)
HARDWARE_PROFILE = None
