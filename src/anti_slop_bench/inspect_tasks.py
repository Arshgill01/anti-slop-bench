"""Native UK AISI inspect_ai @task, @scorer, and @metric definitions for anti-slop-bench."""

from __future__ import annotations

from typing import Any

from anti_slop_bench.prose_detectors import analyze_prose
from anti_slop_bench.tasks_catalog import get_tasks


def _require_inspect_ai():
    try:
        import inspect_ai  # type: ignore
        return inspect_ai
    except ImportError as exc:
        raise ImportError(
            "inspect-ai is required to run inspect eval tasks. "
            "Install via `uv pip install inspect-ai` or run via `uv run --with inspect-ai inspect eval ...`."
        ) from exc


def build_inspect_samples(track: str) -> list[dict[str, Any]]:
    """Build inspect_ai-compatible Sample payload dicts (usable offline without inspect_ai installed)."""
    tasks = get_tasks(track)  # type: ignore[arg-type]
    return [
        {
            "id": t.task_id,
            "input": t.prompt,
            "target": t.expected_first_action,
            "metadata": {
                "track": t.track,
                "title": t.title,
                "domain": t.domain,
                "stranger_task": t.stranger_task,
                "primary_object": t.primary_object,
                "inconvenient_data_edge_case": t.inconvenient_data_edge_case,
                "required_evidence": list(t.required_evidence),
                "max_words": t.max_words,
            },
        }
        for t in tasks
    ]


def _score_prose_output(completion: str, metadata: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    tel = analyze_prose(completion)
    req = metadata.get("required_evidence") or []
    low = completion.lower()
    req_hits = sum(1 for r in req if str(r).lower() in low)
    req_cov = (req_hits / len(req)) if req else 1.0
    max_words = metadata.get("max_words")
    length_ok = True if max_words is None else (tel.word_count <= int(max_words * 1.15))
    # Anti-slop quality score in [0, 1]: high evidence coverage + low slop_index + obeys word cap.
    cleanliness = max(0.0, 1.0 - (tel.slop_index / 100.0))
    val = round(0.65 * cleanliness + 0.25 * req_cov + (0.10 if length_ok else 0.0), 4)
    return val, {
        "slop_index": tel.slop_index,
        "word_count": tel.word_count,
        "required_evidence_coverage": round(req_cov, 4),
        "length_ok": length_ok,
        "banned_lexicon_hits": tel.banned_lexicon_hits,
    }


try:
    from inspect_ai import Task, task  # type: ignore
    from inspect_ai.dataset import MemoryDataset, Sample  # type: ignore
    from inspect_ai.scorer import Score, Target, mean, scorer  # type: ignore
    from inspect_ai.solver import generate, system_message  # type: ignore

    @scorer(metrics=[mean()])
    def prose_anti_slop_scorer():
        async def score(state, target: Target) -> Score:
            val, meta = _score_prose_output(state.output.completion or "", state.metadata)
            return Score(
                value=val,
                answer=state.output.completion,
                explanation=f"slop_index={meta['slop_index']} evidence_cov={meta['required_evidence_coverage']}",
                metadata=meta,
            )

        return score

    @task
    def anti_slop_prose() -> Task:
        samples = [Sample(**s) for s in build_inspect_samples("prose")]
        return Task(
            dataset=MemoryDataset(samples=samples, name="anti_slop_prose"),
            solver=[
                system_message(
                    "Write crisp, proof-backed technical prose. Avoid marketing clichés, "
                    "em-dash flourishes, and neat 3-beat LLM slogans. Respect word limits."
                ),
                generate(),
            ],
            scorer=prose_anti_slop_scorer(),
        )

    @task
    def anti_slop_ui() -> Task:
        samples = [Sample(**s) for s in build_inspect_samples("ui")]
        return Task(
            dataset=MemoryDataset(samples=samples, name="anti_slop_ui"),
            solver=[
                system_message(
                    "Return a single self-contained HTML5 document (inline CSS and JS, zero external CDNs). "
                    "Design specifically for the user's object and task at both 1440x960 and 390x844."
                ),
                generate(),
            ],
            scorer=prose_anti_slop_scorer(),  # Lane 1 replaces with full Playwright DOM + blind judge scorer
        )

except ImportError:
    # Offline fallback when inspect_ai is not installed in the base interpreter.
    def anti_slop_prose():  # type: ignore[misc]
        _require_inspect_ai()

    def anti_slop_ui():  # type: ignore[misc]
        _require_inspect_ai()
