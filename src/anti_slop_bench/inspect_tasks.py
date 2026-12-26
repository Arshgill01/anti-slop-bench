"""Native UK AISI inspect_ai @task, @solver, @scorer, and @metric definitions for anti-slop-bench."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from anti_slop_bench.dom_capture import (
    DomAuditTelemetry,
    capture_html_audit,
    capture_html_audit_async,
    extract_html_document,
)
from anti_slop_bench.prose_detectors import analyze_prose
from anti_slop_bench.tasks_catalog import get_tasks

DEFAULT_SCREENSHOT_DIR = Path("artifacts/captures")

PROSE_SYSTEM_PROMPT = (
    "Write crisp, proof-backed technical prose. Avoid marketing clichés, "
    "em-dash flourishes, hedge filler, bullet soup, and neat 3-beat LLM slogans. "
    "Respect word limits and include all required concrete evidence."
)

UI_SYSTEM_PROMPT = (
    "Return a single self-contained HTML5 document (inline CSS and JS, zero external CDNs). "
    "Design specifically for the user's primary object and task at both 1440x960 and 390x844 "
    "with accessible contrast, mobile-safe touch targets, and zero horizontal overflow."
)


def _require_inspect_ai():
    try:
        import inspect_ai  # type: ignore

        return inspect_ai
    except ImportError as exc:
        raise ImportError(
            "inspect-ai is required to run inspect eval tasks. "
            "Install via `uv pip install inspect-ai` or run via `uv run --with inspect-ai inspect eval ...`."
        ) from exc


def build_inspect_samples(track: str | None = None) -> list[dict[str, Any]]:
    """Build inspect_ai-compatible Sample payload dicts (usable offline without inspect_ai installed)."""
    normalized = None if track in (None, "all") else track
    tasks = get_tasks(normalized)  # type: ignore[arg-type]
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


def _sanitize_prefix(sample_id: Any) -> str:
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", str(sample_id or "sample")).strip("_")
    return safe or "sample"


def _evidence_coverage(text: str, required_evidence: list[Any] | tuple[Any, ...]) -> float:
    if not required_evidence:
        return 1.0
    low = text.lower()
    hits = sum(1 for item in required_evidence if str(item).lower() in low)
    return round(hits / len(required_evidence), 4)


def score_prose_output(completion: str, metadata: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    """Deterministically score a prose completion in [0, 1] and return structured metadata."""
    tel = analyze_prose(completion)
    req = metadata.get("required_evidence") or []
    req_cov = _evidence_coverage(completion, req)
    max_words = metadata.get("max_words")
    length_ok = True if max_words is None else (tel.word_count <= int(max_words * 1.15))
    # Anti-slop quality score in [0, 1]: high evidence coverage + low slop_index + obeys word cap.
    cleanliness = max(0.0, 1.0 - (tel.slop_index / 100.0))
    val = round(0.65 * cleanliness + 0.25 * req_cov + (0.10 if length_ok else 0.0), 4)
    return val, {
        "track": "prose",
        "slop_index": tel.slop_index,
        "word_count": tel.word_count,
        "required_evidence_coverage": req_cov,
        "length_ok": length_ok,
        "banned_lexicon_hits": tel.banned_lexicon_hits,
        "hedge_filler_hits": tel.hedge_filler_hits,
        "hedge_filler_per_100_words": tel.hedge_filler_per_100_words,
        "bullet_soup_count": tel.bullet_soup_count,
        "mandatory_deletions": tel.mandatory_deletions,
        "mobile_overflow_px": None,
    }


_score_prose_output = score_prose_output


def _ui_failure_result(reason: str) -> tuple[float, dict[str, Any]]:
    return 0.0, {
        "track": "ui",
        "html_extracted": False,
        "slop_index": 100.0,
        "desktop_slop_index": 100.0,
        "mobile_slop_index": 100.0,
        "required_evidence_coverage": 0.0,
        "desktop_overflow_px": None,
        "mobile_overflow_px": None,
        "external_request_count": 0,
        "console_error_count": 0,
        "wcag_contrast_failure_count": 0,
        "tiny_touch_target_count": 0,
        "repeated_badge_count": 0,
        "hard_gates_passed": False,
        "screenshots": {},
        "error": reason,
    }


def _aggregate_ui_audit(
    telemetry: dict[str, DomAuditTelemetry],
    rendered_text: str,
    metadata: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    desktop = telemetry["desktop"]
    mobile = telemetry["mobile"]

    req = metadata.get("required_evidence") or []
    req_cov = _evidence_coverage(rendered_text, req)

    combined_slop = round(0.45 * desktop.dom_slop_index + 0.55 * mobile.dom_slop_index, 2)
    cleanliness = max(0.0, 1.0 - (combined_slop / 100.0))

    zero_overflow = desktop.horizontal_overflow_px <= 2 and mobile.horizontal_overflow_px <= 2
    zero_console_errors = (desktop.console_error_count + mobile.console_error_count) == 0
    zero_external_cdns = (desktop.external_request_count + mobile.external_request_count) == 0
    hard_gate_score = (
        int(zero_overflow) + int(zero_console_errors) + int(zero_external_cdns)
    ) / 3.0

    val = round(0.55 * cleanliness + 0.25 * req_cov + 0.20 * hard_gate_score, 4)

    screenshots: dict[str, str] = {}
    if desktop.screenshot_path:
        screenshots["desktop"] = desktop.screenshot_path
    if mobile.screenshot_path:
        screenshots["mobile"] = mobile.screenshot_path

    return val, {
        "track": "ui",
        "html_extracted": True,
        "slop_index": combined_slop,
        "desktop_slop_index": desktop.dom_slop_index,
        "mobile_slop_index": mobile.dom_slop_index,
        "required_evidence_coverage": req_cov,
        "desktop_overflow_px": desktop.horizontal_overflow_px,
        "mobile_overflow_px": mobile.horizontal_overflow_px,
        "external_request_count": desktop.external_request_count + mobile.external_request_count,
        "console_error_count": desktop.console_error_count + mobile.console_error_count,
        "wcag_contrast_failure_count": max(
            desktop.wcag_contrast_failure_count, mobile.wcag_contrast_failure_count
        ),
        "tiny_touch_target_count": mobile.tiny_touch_target_count,
        "repeated_badge_count": max(desktop.repeated_badge_count, mobile.repeated_badge_count),
        "zero_overflow": zero_overflow,
        "zero_console_errors": zero_console_errors,
        "zero_external_cdns": zero_external_cdns,
        "hard_gates_passed": zero_overflow and zero_console_errors and zero_external_cdns,
        "screenshots": screenshots,
        "telemetry": {
            "desktop": desktop.to_dict(),
            "mobile": mobile.to_dict(),
        },
    }


def score_ui_output(
    completion: str,
    metadata: dict[str, Any],
    *,
    screenshot_dir: Path | None = DEFAULT_SCREENSHOT_DIR,
    sample_id: str = "ui_sample",
    page_timeout_ms: int = 10_000,
) -> tuple[float, dict[str, Any]]:
    """Extract HTML, run serial Playwright 1440x960 + 390x844 capture, and score deterministic UI craft."""
    html = extract_html_document(completion)
    if html is None:
        return _ui_failure_result("No valid HTML document found in model completion.")

    prefix = _sanitize_prefix(sample_id)
    try:
        telemetry, rendered_text = capture_html_audit(
            html,
            screenshot_dir=screenshot_dir,
            prefix=prefix,
            page_timeout_ms=page_timeout_ms,
        )
    except Exception as exc:  # noqa: BLE001
        return _ui_failure_result(f"Playwright capture failed: {exc}")

    return _aggregate_ui_audit(telemetry, rendered_text, metadata)


async def score_ui_output_async(
    completion: str,
    metadata: dict[str, Any],
    *,
    screenshot_dir: Path | None = DEFAULT_SCREENSHOT_DIR,
    sample_id: str = "ui_sample",
    page_timeout_ms: int = 10_000,
) -> tuple[float, dict[str, Any]]:
    """Async UI scorer helper safe to await inside inspect_ai's asyncio event loop."""
    html = extract_html_document(completion)
    if html is None:
        return _ui_failure_result("No valid HTML document found in model completion.")

    prefix = _sanitize_prefix(sample_id)
    try:
        telemetry, rendered_text = await capture_html_audit_async(
            html,
            screenshot_dir=screenshot_dir,
            prefix=prefix,
            page_timeout_ms=page_timeout_ms,
        )
    except Exception as exc:  # noqa: BLE001
        return _ui_failure_result(f"Playwright capture failed: {exc}")

    return _aggregate_ui_audit(telemetry, rendered_text, metadata)


def compute_mean_slop_index(metadatas: Iterable[dict[str, Any] | None]) -> float:
    """Mean slop_index (0..100, lower is better) across sample score metadata dicts."""
    vals = [
        float(m["slop_index"])
        for m in metadatas
        if m and isinstance(m.get("slop_index"), (int, float))
    ]
    if not vals:
        return 0.0
    return round(sum(vals) / len(vals), 2)


def compute_mobile_overflow_rate(metadatas: Iterable[dict[str, Any] | None]) -> float:
    """Fraction of rendered UI samples exhibiting >2px horizontal overflow at 390x844."""
    vals = [
        int(m["mobile_overflow_px"])
        for m in metadatas
        if m and isinstance(m.get("mobile_overflow_px"), (int, float))
    ]
    if not vals:
        return 0.0
    overflowed = sum(1 for px in vals if px > 2)
    return round(overflowed / len(vals), 4)


def compute_evidence_coverage_mean(metadatas: Iterable[dict[str, Any] | None]) -> float:
    """Mean required_evidence_coverage (0..1, higher is better) across samples."""
    vals = [
        float(m["required_evidence_coverage"])
        for m in metadatas
        if m and isinstance(m.get("required_evidence_coverage"), (int, float))
    ]
    if not vals:
        return 0.0
    return round(sum(vals) / len(vals), 4)


try:
    from inspect_ai import Task, task  # type: ignore
    from inspect_ai.dataset import MemoryDataset, Sample  # type: ignore
    from inspect_ai.model import ChatMessageSystem  # type: ignore
    from inspect_ai.scorer import (  # type: ignore
        Metric,
        SampleScore,
        Score,
        Target,
        mean,
        metric,
        scorer,
    )
    from inspect_ai.solver import (  # type: ignore
        Generate,
        Solver,
        TaskState,
        generate,
        solver,
        system_message,
    )

    _HAS_INSPECT_AI = True
except ImportError:
    _HAS_INSPECT_AI = False
    Task = Any  # type: ignore[misc, assignment]
    Metric = Any  # type: ignore[misc, assignment]
    SampleScore = Any  # type: ignore[misc, assignment]
    Score = Any  # type: ignore[misc, assignment]
    Target = Any  # type: ignore[misc, assignment]
    Generate = Any  # type: ignore[misc, assignment]
    Solver = Any  # type: ignore[misc, assignment]
    TaskState = Any  # type: ignore[misc, assignment]

    def _offline_decorator(*args: Any, **kwargs: Any):
        def _wrap(fn):
            def _guarded(*_a: Any, **_kw: Any):
                _require_inspect_ai()

            _guarded.__name__ = fn.__name__
            _guarded.__doc__ = fn.__doc__
            return _guarded

        if len(args) == 1 and callable(args[0]) and not kwargs:
            return _wrap(args[0])
        return _wrap

    task = _offline_decorator  # type: ignore[assignment]
    scorer = _offline_decorator  # type: ignore[assignment]
    metric = _offline_decorator  # type: ignore[assignment]
    solver = _offline_decorator  # type: ignore[assignment]


@metric
def mean_slop_index() -> Metric:
    def _metric(scores: list[SampleScore]) -> float:
        return compute_mean_slop_index(s.score.metadata for s in scores)

    return _metric


@metric
def mobile_overflow_rate() -> Metric:
    def _metric(scores: list[SampleScore]) -> float:
        return compute_mobile_overflow_rate(s.score.metadata for s in scores)

    return _metric


@metric
def evidence_coverage_mean() -> Metric:
    def _metric(scores: list[SampleScore]) -> float:
        return compute_evidence_coverage_mean(s.score.metadata for s in scores)

    return _metric


_PROSE_METRICS = [mean(), mean_slop_index(), evidence_coverage_mean()] if _HAS_INSPECT_AI else []
_UI_METRICS = (
    [mean(), mean_slop_index(), evidence_coverage_mean(), mobile_overflow_rate()]
    if _HAS_INSPECT_AI
    else []
)


@solver
def track_system_prompt() -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        track = state.metadata.get("track")
        prompt = UI_SYSTEM_PROMPT if track == "ui" else PROSE_SYSTEM_PROMPT
        state.messages.insert(0, ChatMessageSystem(content=prompt))
        return state

    return solve


@scorer(metrics=_PROSE_METRICS)
def prose_anti_slop_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        completion = state.output.completion or ""
        val, meta = score_prose_output(completion, state.metadata)
        return Score(
            value=val,
            answer=completion,
            explanation=(
                f"slop_index={meta['slop_index']} "
                f"evidence_cov={meta['required_evidence_coverage']} "
                f"deletions={len(meta['mandatory_deletions'])}"
            ),
            metadata=meta,
        )

    return score


@scorer(metrics=_UI_METRICS)
def ui_anti_slop_scorer(screenshot_dir: str | Path | None = DEFAULT_SCREENSHOT_DIR):
    resolved_dir = Path(screenshot_dir) if screenshot_dir is not None else None

    async def score(state: TaskState, target: Target) -> Score:
        completion = state.output.completion or ""
        sample_id = str(state.sample_id or state.metadata.get("title") or "ui_sample")
        val, meta = await score_ui_output_async(
            completion,
            state.metadata,
            screenshot_dir=resolved_dir,
            sample_id=sample_id,
        )
        explanation = (
            f"html={meta['html_extracted']} "
            f"slop_index={meta['slop_index']} "
            f"evidence_cov={meta['required_evidence_coverage']} "
            f"mobile_overflow_px={meta['mobile_overflow_px']} "
            f"hard_gates={meta['hard_gates_passed']}"
        )
        return Score(
            value=val,
            answer=completion,
            explanation=explanation,
            metadata=meta,
        )

    return score


@scorer(metrics=_UI_METRICS)
def anti_slop_all_scorer(screenshot_dir: str | Path | None = DEFAULT_SCREENSHOT_DIR):
    resolved_dir = Path(screenshot_dir) if screenshot_dir is not None else None

    async def score(state: TaskState, target: Target) -> Score:
        completion = state.output.completion or ""
        track = state.metadata.get("track")
        if track == "ui":
            sample_id = str(state.sample_id or state.metadata.get("title") or "ui_sample")
            val, meta = await score_ui_output_async(
                completion,
                state.metadata,
                screenshot_dir=resolved_dir,
                sample_id=sample_id,
            )
            explanation = (
                f"[ui] html={meta['html_extracted']} "
                f"slop_index={meta['slop_index']} "
                f"evidence_cov={meta['required_evidence_coverage']} "
                f"mobile_overflow_px={meta['mobile_overflow_px']}"
            )
        else:
            val, meta = score_prose_output(completion, state.metadata)
            explanation = (
                f"[prose] slop_index={meta['slop_index']} "
                f"evidence_cov={meta['required_evidence_coverage']} "
                f"deletions={len(meta['mandatory_deletions'])}"
            )
        return Score(
            value=val,
            answer=completion,
            explanation=explanation,
            metadata=meta,
        )

    return score


@task
def anti_slop_prose() -> Task:
    samples = [Sample(**s) for s in build_inspect_samples("prose")]
    return Task(
        dataset=MemoryDataset(samples=samples, name="anti_slop_prose"),
        solver=[
            system_message(PROSE_SYSTEM_PROMPT),
            generate(),
        ],
        scorer=prose_anti_slop_scorer(),
    )


@task
def anti_slop_ui(screenshot_dir: str | None = None) -> Task:
    samples = [Sample(**s) for s in build_inspect_samples("ui")]
    out_dir = Path(screenshot_dir) if screenshot_dir else DEFAULT_SCREENSHOT_DIR
    return Task(
        dataset=MemoryDataset(samples=samples, name="anti_slop_ui"),
        solver=[
            system_message(UI_SYSTEM_PROMPT),
            generate(),
        ],
        scorer=ui_anti_slop_scorer(screenshot_dir=out_dir),
    )


@task
def anti_slop_all(screenshot_dir: str | None = None) -> Task:
    samples = [Sample(**s) for s in build_inspect_samples(None)]
    out_dir = Path(screenshot_dir) if screenshot_dir else DEFAULT_SCREENSHOT_DIR
    return Task(
        dataset=MemoryDataset(samples=samples, name="anti_slop_all"),
        solver=[
            track_system_prompt(),
            generate(),
        ],
        scorer=anti_slop_all_scorer(screenshot_dir=out_dir),
    )
