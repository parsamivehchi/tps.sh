"""Claude request bodies, speed math and batch judging, checked offline (no network, no key).

Run from the repo root:  python -m pytest -q
"""

import asyncio
import json
import re
from types import SimpleNamespace as NS

import pytest

import llm_bench.judge.scorer as scorer
import llm_bench.models.anthropic_adapter as adapter_module
from llm_bench.config import DEFAULT_MAX_TOKENS, JUDGE_MODEL, MODEL_BY_NAME
from llm_bench.models.registry import create_adapter
from llm_bench.prompts.loader import Prompt
from llm_bench.runner import executor

# Each of these is a 400 on the 5.6 models, or on a batch request.
REJECTED = ("thinking", "temperature", "top_p", "top_k", "tool_choice", "speed", "fallbacks")
NEW = {"Claude Sonnet 5.6": ("claude-sonnet-5-6", 2.0, 10.0), "Claude Opus 5.6": ("claude-opus-5-6", 4.0, 20.0)}
OLD = {
    "Claude Haiku 4.5": ("claude-haiku-4-5", 1.0, 5.0),
    "Claude Sonnet 4.6": ("claude-sonnet-4-6", 3.0, 15.0),
    "Claude Opus 4.6": ("claude-opus-4-6", 5.0, 25.0),
}


@pytest.fixture(autouse=True)
def fake_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-real")


def test_old_and_new_models_resolve_with_their_own_price():
    for name, (model_id, cost_in, cost_out) in {**OLD, **NEW}.items():
        m = MODEL_BY_NAME[name]
        assert (m.model_id, m.cost_input, m.cost_output) == (model_id, cost_in, cost_out)


# ---- Requests ----

def _sent_by_run_single(monkeypatch, tmp_path, name):
    """The body run_single sends for a model, with the stream replaced."""
    sent = {}

    def create(model):
        adapter = create_adapter(model)

        def stream(**kwargs):
            sent.update(kwargs)
            raise RuntimeError("stop here")

        adapter.client = NS(messages=NS(stream=stream))
        return adapter

    monkeypatch.setattr(executor, "create_adapter", create)
    prompt = Prompt(id="p", title="t", category="c", system="SYS", prompt="Q")
    asyncio.run(executor.run_single(MODEL_BY_NAME[name], prompt, tmp_path))
    return sent


@pytest.mark.parametrize("name", OLD)
def test_requests_for_the_earlier_models_did_not_change(monkeypatch, tmp_path, name):
    assert _sent_by_run_single(monkeypatch, tmp_path, name) == {
        "model": OLD[name][0],
        "max_tokens": DEFAULT_MAX_TOKENS,
        "messages": [{"role": "user", "content": "Q"}],
        "system": "SYS",
    }


@pytest.mark.parametrize("name", NEW)
def test_requests_for_the_5_6_models(monkeypatch, tmp_path, name):
    sent = _sent_by_run_single(monkeypatch, tmp_path, name)
    assert sent["model"] == NEW[name][0]
    assert sent["output_config"] == {"effort": "low"}
    assert sent["max_tokens"] == 16000
    assert not [k for k in REJECTED if k in sent]


# ---- Speed and cost ----

def _generate(monkeypatch, name, stop_reason, usage):
    """Run generate() on a fake stream: first text at 2 s, done at 4 s."""
    clock = iter([0.0, 2.0, 4.0])
    monkeypatch.setattr(adapter_module, "time", NS(perf_counter=lambda: next(clock)))

    class Stream:
        text_stream = ["hello"]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_final_message(self):
            return NS(usage=usage, stop_reason=stop_reason)

    adapter = create_adapter(MODEL_BY_NAME[name])
    adapter.client = NS(messages=NS(stream=lambda **kwargs: Stream()))
    return asyncio.run(adapter.generate("Q"))


def test_thinking_tokens_are_billed_but_do_not_count_as_speed(monkeypatch):
    usage = NS(input_tokens=1000, output_tokens=1000, output_tokens_details=NS(thinking_tokens=800))
    r = _generate(monkeypatch, "Claude Opus 5.6", "end_turn", usage)
    assert r.ttft_ms == 2000
    assert r.tokens_per_sec == 100  # 200 visible tokens in 2 s, not 1000
    assert r.output_tokens == 1000
    assert r.cost_usd == pytest.approx(1000 * 4 / 1e6 + 1000 * 20 / 1e6)
    assert r.metadata == {"stop_reason": "end_turn", "effort": "low", "thinking_tokens": 800}
    assert r.error is None


def test_speed_is_unchanged_for_a_model_that_did_not_think(monkeypatch):
    usage = NS(input_tokens=10, output_tokens=500, output_tokens_details=None)
    assert _generate(monkeypatch, "Claude Opus 4.6", "end_turn", usage).tokens_per_sec == 250


def test_a_refusal_is_an_error_not_a_score(monkeypatch):
    usage = NS(input_tokens=10, output_tokens=1, output_tokens_details=None)
    assert _generate(monkeypatch, "Claude Opus 5.6", "refusal", usage).error == "refusal"


# ---- Judge ----

RESULTS = [
    {"model_name": "qwen2.5-coder:14b", "prompt_id": "p1", "output": "x" * 9000, "error": None},
    {"model_name": "Claude Opus 4.6", "prompt_id": "p1", "output": "b", "error": None},
    {"model_name": "glm-4.7-flash", "prompt_id": "p2", "output": "c", "error": None},
    {"model_name": "phi4:14b", "prompt_id": "p2", "output": "", "error": "timeout"},
]
SCORES = {"correctness": 10, "completeness": 8, "clarity": 6, "reasoning": "ok"}


def _answer(i, stop_reason="end_turn", kind="succeeded"):
    message = NS(
        stop_reason=stop_reason,
        content=[NS(type="thinking", thinking="", signature="s"), NS(type="text", text=json.dumps(SCORES))],
        usage=NS(input_tokens=100, output_tokens=50),
    )
    return NS(custom_id=f"result-{i}", result=NS(type=kind, message=message))


class FakeBatches:
    def __init__(self, answers):
        self.answers, self.created, self.polls = answers, [], 0

    def create(self, requests):
        self.created.append(requests)
        return NS(id=f"batch-{len(self.created)}")

    def retrieve(self, batch_id):
        self.polls += 1
        return NS(processing_status="ended" if self.polls > 1 else "in_progress")

    def results(self, batch_id):
        return iter(self.answers)


@pytest.fixture
def judged(monkeypatch, tmp_path):
    """A run on disk and a fake Batches API. Answers come back in the wrong order."""
    monkeypatch.setattr(scorer, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(scorer, "SCORED_DIR", tmp_path / "scored")
    monkeypatch.setattr(scorer, "BATCH_POLL_SECONDS", 0)
    results_file = tmp_path / "results" / "r1" / "results.json"
    results_file.parent.mkdir(parents=True)
    results_file.write_text(json.dumps(RESULTS))
    batches = FakeBatches([_answer(2, stop_reason="refusal"), _answer(1), _answer(0)])
    monkeypatch.setattr(scorer.anthropic, "Anthropic", lambda: NS(messages=NS(batches=batches)))
    return NS(batches=batches, results_file=results_file, scored=tmp_path / "scored" / "r1" / "scored_results.json")


def test_judge_requests():
    requests = scorer.build_judge_requests(RESULTS[:3])
    assert [r["custom_id"] for r in requests] == ["result-0", "result-1", "result-2"]
    for r in requests:
        assert re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", r["custom_id"])
        assert r["params"]["model"] == "claude-sonnet-5-6"
        assert r["params"]["output_config"] == {"effort": "low"}
        assert r["params"]["max_tokens"] >= 4096
        assert not [k for k in (*REJECTED, "stream") if k in r["params"]]
        assert r["params"]["messages"][-1]["role"] == "user"
    assert requests[0]["params"]["messages"][0]["content"].count("x" * 8000) == 1
    assert "x" * 8001 not in requests[0]["params"]["messages"][0]["content"]


def test_judge_scores_land_on_the_right_result(judged):
    asyncio.run(scorer.judge_run("r1"))
    scored = json.loads(judged.scored.read_text())
    assert [s["model_name"] for s in scored] == [r["model_name"] for r in RESULTS[:3]]
    assert scored[0]["scores"]["weighted"] == 8.3
    assert [s.get("self_bias_flag") for s in scored] == [False, True, None]
    assert scored[0]["judge_model"] == JUDGE_MODEL
    # An answer that did not finish normally is an error, even when its text parses.
    assert scored[2]["scores"] is None
    assert scored[2]["judge_error"] == "stop_reason refusal"


def test_a_submitted_batch_is_collected_not_paid_for_twice(judged):
    asyncio.run(scorer.judge_run("r1", submit_only=True))
    assert not judged.scored.exists()
    asyncio.run(scorer.judge_run("r1"))
    assert judged.scored.exists()
    assert len(judged.batches.created) == 1
    # Once collected, judging again is a new batch.
    asyncio.run(scorer.judge_run("r1", submit_only=True))
    assert len(judged.batches.created) == 2


def test_a_changed_run_is_not_matched_to_an_old_batch(judged):
    asyncio.run(scorer.judge_run("r1", submit_only=True))
    judged.results_file.write_text(json.dumps(RESULTS[1:]))
    asyncio.run(scorer.judge_run("r1"))
    assert not judged.scored.exists()
    assert len(judged.batches.created) == 1
