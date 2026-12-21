"""Send outputs to Claude Sonnet for quality scoring, through the Message Batches API."""

import asyncio
import json
import re
from datetime import datetime
from pathlib import Path

import anthropic
from rich.console import Console

from llm_bench.config import (
    JUDGE_MODEL, JUDGE_EFFORT, JUDGE_MAX_TOKENS, JUDGE_COST_INPUT, JUDGE_COST_OUTPUT,
    QUALITY_WEIGHTS, RESULTS_DIR, SCORED_DIR,
)
from llm_bench.judge.templates import JUDGE_SYSTEM_PROMPT, JUDGE_USER_TEMPLATE
from llm_bench.prompts.loader import load_all_prompts

console = Console()

BATCH_POLL_SECONDS = 60


def _parse_judge_response(text: str) -> dict:
    """Parse judge response JSON, handling possible markdown wrapping."""
    text = text.strip()
    # Strip markdown code fences if present
    match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if match:
        text = match.group(1)
    # Try to find JSON object
    match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
    if match:
        text = match.group(0)
    return json.loads(text)


def _compute_weighted_score(scores: dict) -> float:
    """Compute weighted quality score from sub-scores."""
    return round(
        scores["correctness"] * QUALITY_WEIGHTS["correctness"]
        + scores["completeness"] * QUALITY_WEIGHTS["completeness"]
        + scores["clarity"] * QUALITY_WEIGHTS["clarity"],
        2,
    )


def _result_keys(valid_results: list[dict]) -> list[list[str]]:
    return [[r["model_name"], r["prompt_id"]] for r in valid_results]


def build_judge_requests(valid_results: list[dict]) -> list[dict]:
    """One batch request per result, built apart from the network so a test can read them.

    custom_id is the position in the list: model names hold characters a custom_id rejects.
    """
    prompts = {p.id: p for p in load_all_prompts()}
    requests = []
    for i, result in enumerate(valid_results):
        original_prompt = prompts.get(result["prompt_id"])
        user_msg = JUDGE_USER_TEMPLATE.format(
            prompt=original_prompt.prompt if original_prompt else "(prompt not found)",
            response=result["output"][:8000],  # Truncate very long outputs
        )
        requests.append({
            "custom_id": f"result-{i}",
            "params": {
                "model": JUDGE_MODEL,
                "max_tokens": JUDGE_MAX_TOKENS,
                "output_config": {"effort": JUDGE_EFFORT},
                "system": JUDGE_SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": user_msg}],
            },
        })
    return requests


def submit_batch(client, valid_results: list[dict], batch_file: Path) -> dict:
    """Submit the judging batch and save its id, so a later call can collect it."""
    batch = client.messages.batches.create(requests=build_judge_requests(valid_results))
    state = {
        "batch_id": batch.id,
        "judge_model": JUDGE_MODEL,
        "submitted_at": datetime.now().isoformat(),
        "collected_at": None,
        "results": _result_keys(valid_results),
    }
    batch_file.parent.mkdir(parents=True, exist_ok=True)
    batch_file.write_text(json.dumps(state, indent=2))
    return state


def _score_entry(result: dict, item, judge_model: str) -> dict:
    """Merge one batch answer into its result. Anything but a complete answer is a judge_error."""
    try:
        if item is None:
            raise ValueError("no answer in the batch")
        if item.result.type != "succeeded":
            raise ValueError(f"batch request {item.result.type}")
        message = item.result.message
        if message.stop_reason != "end_turn":
            raise ValueError(f"stop_reason {message.stop_reason}")
        # Read by type, not position: a thinking block comes first.
        text = "".join(block.text for block in message.content if block.type == "text")
        scores = _parse_judge_response(text)

        return {
            **result,
            "scores": {
                "correctness": scores["correctness"],
                "completeness": scores["completeness"],
                "clarity": scores["clarity"],
                "weighted": _compute_weighted_score(scores),
                "reasoning": scores.get("reasoning", ""),
            },
            "judge_model": judge_model,
            # Add bias flag for Claude-judging-Claude
            "self_bias_flag": "Claude" in result["model_name"],
            "judge_input_tokens": message.usage.input_tokens,
            "judge_output_tokens": message.usage.output_tokens,
        }
    except Exception as e:
        console.print(f"  [red]Judge error for {result['model_name']}/{result['prompt_id']}: {e}[/]")
        return {**result, "scores": None, "judge_error": str(e)}


def collect_batch(client, state: dict, valid_results: list[dict]) -> list[dict]:
    """Scored results in the order of valid_results (a batch answers in any order)."""
    items = {item.custom_id: item for item in client.messages.batches.results(state["batch_id"])}
    return [
        _score_entry(result, items.get(f"result-{i}"), state["judge_model"])
        for i, result in enumerate(valid_results)
    ]


async def judge_run(run_id: str, submit_only: bool = False) -> None:
    """Score all outputs in a run using Claude Sonnet as judge.

    Submits one batch, waits for it and writes scored_results.json. A batch that was submitted
    but not collected yet is picked up again, so stopping the wait never pays for it twice.
    """
    results_file = RESULTS_DIR / run_id / "results.json"
    if not results_file.exists():
        console.print(f"[red]Results not found: {results_file}[/]")
        return

    # Filter out errored results
    valid_results = [r for r in json.loads(results_file.read_text()) if not r.get("error")]
    if not valid_results:
        console.print(f"[red]No outputs to judge in run {run_id}[/]")
        return

    scored_dir = SCORED_DIR / run_id
    batch_file = scored_dir / "judge_batch.json"
    client = anthropic.Anthropic()

    state = json.loads(batch_file.read_text()) if batch_file.exists() else None
    if state and not state["collected_at"]:
        if state["results"] != _result_keys(valid_results):
            console.print(f"[red]results.json changed after batch {state['batch_id']} was submitted. "
                          f"Remove {batch_file} to judge again.[/]")
            return
        console.print(f"\n[bold cyan]Picking up batch {state['batch_id']} for run {run_id}[/]")
    else:
        state = submit_batch(client, valid_results, batch_file)
        console.print(f"\n[bold cyan]Judging {len(valid_results)} outputs from run {run_id}[/]")
        console.print(f"  Submitted as batch {state['batch_id']}")

    if submit_only:
        console.print(f"  Collect later with: python -m llm_bench judge {run_id}")
        return

    console.print("  Waiting for the batch (most finish within an hour, 24 hours at most) ...")
    while client.messages.batches.retrieve(state["batch_id"]).processing_status != "ended":
        await asyncio.sleep(BATCH_POLL_SECONDS)

    # Save scored results
    scored_results = collect_batch(client, state, valid_results)
    (scored_dir / "scored_results.json").write_text(json.dumps(scored_results, indent=2))
    batch_file.write_text(json.dumps({**state, "collected_at": datetime.now().isoformat()}, indent=2))

    # Summary
    valid_scores = [s for s in scored_results if s.get("scores")]
    if valid_scores:
        avg_weighted = sum(s["scores"]["weighted"] for s in valid_scores) / len(valid_scores)
        total_judge_cost = sum(
            (s.get("judge_input_tokens", 0) * JUDGE_COST_INPUT / 1_000_000)
            + (s.get("judge_output_tokens", 0) * JUDGE_COST_OUTPUT / 1_000_000)
            for s in valid_scores
        )
        console.print(f"\n[bold green]Judging complete![/]")
        console.print(f"  Scored: {len(valid_scores)}/{len(valid_results)} outputs")
        console.print(f"  Average weighted score: {avg_weighted:.2f}/10")
        console.print(f"  Judging cost: ${total_judge_cost:.4f}")
        console.print(f"  Saved to: {scored_dir}")

        # Flag bias
        biased = [s for s in valid_scores if s.get("self_bias_flag")]
        if biased:
            console.print(f"  [yellow]Note: {len(biased)} scores flagged for Claude-judging-Claude bias[/]")
