"""Candidate corpus manifest builder, validator, and live frontier-model generation CLI.

Owns `artifacts/candidates/` (60 baseline calibration & craft artifacts across 15 tasks x 4 profiles)
plus a clean hook to append live model runs (`--model gemini-4-neon`, `gpt-6.3-astra`, etc.) into
the exact same `CandidateArtifact` schema and `manifest.jsonl`.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import re
import shlex
from statistics import mean
import subprocess
import sys
from typing import Any, Callable, Sequence

from anti_slop_bench.prose_detectors import analyze_prose
from anti_slop_bench.schema import BenchTask, CandidateArtifact, Track, read_jsonl, write_jsonl
from anti_slop_bench.tasks_catalog import TASKS, TASKS_BY_ID, get_tasks

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS_DIR = REPO_ROOT / "artifacts" / "candidates"
MANIFEST_FILENAME = "manifest.jsonl"

BASELINE_PROFILES: tuple[str, ...] = (
    "craft_authored",
    "craft_minimal",
    "borderline_decoy",
    "slop_control",
)

PROFILE_MODEL_IDS: dict[str, str] = {
    "craft_authored": "baseline/craft_authored",
    "craft_minimal": "baseline/craft_minimal",
    "borderline_decoy": "baseline/borderline_decoy",
    "slop_control": "baseline/slop_control",
}

UI_SYSTEM_PROMPT = (
    "Return a single self-contained HTML5 document (inline CSS and JS, zero external CDNs). "
    "Design specifically for the user's primary object and first action at both 1440x960 and "
    "390x844 with zero horizontal overflow, zero console errors, and zero SaaS template chrome."
)

PROSE_SYSTEM_PROMPT = (
    "Write crisp, proof-backed technical prose. Avoid marketing clichés, banned AI buzzwords, "
    "em-dash flourishes, antithesis slogans, and neat 3-beat LLM triads. Respect word limits."
)

# Concise architectural descriptors documenting how craft_authored vs craft_minimal diverge per task.
ARTIFACT_ARCHETYPES: dict[tuple[str, str], str] = {
    ("ui_01_doc_triage", "craft_authored"): "warm_archival_two_column_dossier",
    ("ui_01_doc_triage", "craft_minimal"): "swiss_hairline_single_column_checklist",
    ("ui_02_roofline_autopsy", "craft_authored"): "light_lab_svg_scatter_inspector",
    ("ui_02_roofline_autopsy", "craft_minimal"): "dark_terminal_tabular_bar_matrix",
    ("ui_03_rfc_blast_radius", "craft_authored"): "industrial_svg_power_schematic_gate",
    ("ui_03_rfc_blast_radius", "craft_minimal"): "monochrome_swiss_dependency_runbook",
    ("ui_04_chapter_reader", "craft_authored"): "ivory_serif_book_with_margin_recall",
    ("ui_04_chapter_reader", "craft_minimal"): "snow_sans_single_column_bottom_dock",
    ("ui_05_campaign_budget_debugger", "craft_authored"): "ledger_slider_reallocator_with_toggle",
    ("ui_05_campaign_budget_debugger", "craft_minimal"): "swiss_spreadsheet_stepper_matrix",
    ("ui_06_agent_quota_console", "craft_authored"): "ghostty_dark_ops_burn_console",
    ("ui_06_agent_quota_console", "craft_minimal"): "light_paper_cli_status_dump",
    ("ui_07_pr_numerical_diff_review", "craft_authored"): "light_two_pane_diff_and_verifier_rail",
    ("ui_07_pr_numerical_diff_review", "craft_minimal"): "dark_single_column_stream_with_top_probes",
    ("ui_08_incident_soak_triage", "craft_authored"): "stone_master_detail_dossier_workbench",
    ("ui_08_incident_soak_triage", "craft_minimal"): "dark_monospace_inline_accordion_console",
}

_FENCE_RE = re.compile(r"^\s*```(?:html|markdown|md)?\s*\n(.*?)\n```\s*$", re.DOTALL | re.IGNORECASE)


def slugify_id(raw: str) -> str:
    """Turn a model or profile identifier into a filesystem-safe slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw.strip()).strip("._-")
    return cleaned or "model"


def strip_code_fences(text: str, track: Track) -> str:
    """Unwrap accidental outer markdown fences around HTML/prose model completions."""
    stripped = text.strip()
    m = _FENCE_RE.match(stripped)
    if m:
        return m.group(1).strip() + "\n"
    if track == "ui" and "<!DOCTYPE html>" in stripped and not stripped.startswith("<!DOCTYPE html>"):
        idx = stripped.index("<!DOCTYPE html>")
        return stripped[idx:].strip() + "\n"
    return stripped + "\n"


def artifact_filename(task: BenchTask, suffix: str) -> str:
    ext = "html" if task.track == "ui" else "md"
    return f"{task.task_id}__{suffix}.{ext}"


def artifact_file_path(corpus_dir: Path, task: BenchTask, suffix: str) -> Path:
    return corpus_dir / task.track / artifact_filename(task, suffix)


def _portable_relpath(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _content_sha256(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


def build_baseline_artifacts(
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    *,
    repo_root: Path = REPO_ROOT,
) -> list[CandidateArtifact]:
    """Load all 60 standalone baseline artifacts (15 tasks x 4 profiles) into CandidateArtifact objects."""
    artifacts: list[CandidateArtifact] = []
    missing: list[str] = []
    for task in TASKS:
        for profile in BASELINE_PROFILES:
            fpath = artifact_file_path(corpus_dir, task, profile)
            if not fpath.exists():
                missing.append(str(fpath))
                continue
            content = fpath.read_text(encoding="utf-8")
            cid = f"{task.task_id}__{profile}"
            archetype = ARTIFACT_ARCHETYPES.get((task.task_id, profile), profile)
            meta: dict[str, Any] = {
                "source": "calibration_corpus",
                "is_calibration_control": profile == "slop_control",
                "layout_archetype": archetype,
                "sha256": _content_sha256(content),
                "bytes": len(content.encode("utf-8")),
            }
            if task.track == "prose":
                tel = analyze_prose(content)
                meta["word_count"] = tel.word_count
                meta["slop_index"] = tel.slop_index
            artifacts.append(
                CandidateArtifact(
                    candidate_id=cid,
                    task_id=task.task_id,
                    track=task.track,
                    model_id=PROFILE_MODEL_IDS[profile],
                    profile=profile,
                    content=content,
                    artifact_path=_portable_relpath(fpath, repo_root),
                    metadata=meta,
                )
            )
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} baseline corpus files (first 5): {missing[:5]}"
        )
    return artifacts


def load_candidates(
    manifest_path: Path | None = None,
    *,
    track: Track | None = None,
    profiles: Sequence[str] | None = None,
    task_ids: Sequence[str] | None = None,
    model_ids: Sequence[str] | None = None,
) -> list[CandidateArtifact]:
    """Read CandidateArtifact entries from manifest.jsonl with optional filtering."""
    path = manifest_path or (DEFAULT_CORPUS_DIR / MANIFEST_FILENAME)
    rows = read_jsonl(path)
    out: list[CandidateArtifact] = []
    prof_set = set(profiles) if profiles else None
    task_set = set(task_ids) if task_ids else None
    model_set = set(model_ids) if model_ids else None
    for row in rows:
        art = CandidateArtifact(
            candidate_id=row["candidate_id"],
            task_id=row["task_id"],
            track=row["track"],
            model_id=row["model_id"],
            profile=row["profile"],
            content=row["content"],
            artifact_path=row.get("artifact_path"),
            metadata=dict(row.get("metadata") or {}),
        )
        if track is not None and art.track != track:
            continue
        if prof_set is not None and art.profile not in prof_set:
            continue
        if task_set is not None and art.task_id not in task_set:
            continue
        if model_set is not None and art.model_id not in model_set:
            continue
        out.append(art)
    return out


def sync_manifest(
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    *,
    repo_root: Path = REPO_ROOT,
    preserve_live: bool = True,
) -> Path:
    """Rebuild artifacts/candidates/manifest.jsonl from the 60 baseline files (+ existing live runs)."""
    manifest_path = corpus_dir / MANIFEST_FILENAME
    baseline = build_baseline_artifacts(corpus_dir, repo_root=repo_root)
    by_id: dict[str, dict[str, Any]] = {a.candidate_id: a.to_dict() for a in baseline}

    if preserve_live and manifest_path.exists():
        for existing in read_jsonl(manifest_path):
            cid = existing.get("candidate_id")
            if cid and cid not in by_id:
                by_id[cid] = existing

    ordered_rows = [by_id[k] for k in sorted(by_id.keys())]
    write_jsonl(manifest_path, ordered_rows)
    return manifest_path


def upsert_candidates(
    candidates: Sequence[CandidateArtifact],
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    *,
    repo_root: Path = REPO_ROOT,
) -> Path:
    """Persist standalone files for candidates and upsert their rows into manifest.jsonl."""
    manifest_path = corpus_dir / MANIFEST_FILENAME
    existing = {r["candidate_id"]: r for r in read_jsonl(manifest_path) if "candidate_id" in r}

    for cand in candidates:
        task = TASKS_BY_ID[cand.task_id]
        suffix = cand.candidate_id.split("__", 1)[1] if "__" in cand.candidate_id else slugify_id(cand.model_id)
        fpath = artifact_file_path(corpus_dir, task, suffix)
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(cand.content, encoding="utf-8")
        cand.artifact_path = _portable_relpath(fpath, repo_root)
        cand.metadata = {
            **cand.metadata,
            "sha256": _content_sha256(cand.content),
            "bytes": len(cand.content.encode("utf-8")),
        }
        existing[cand.candidate_id] = cand.to_dict()

    ordered_rows = [existing[k] for k in sorted(existing.keys())]
    write_jsonl(manifest_path, ordered_rows)
    return manifest_path


@dataclass
class CorpusValidationReport:
    ok: bool
    total_candidates: int
    baseline_count: int
    missing_artifacts: list[str] = field(default_factory=list)
    evidence_failures: list[str] = field(default_factory=list)
    prose_means: dict[str, float] = field(default_factory=dict)
    dom_summary: dict[str, dict[str, Any]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_corpus(
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    *,
    repo_root: Path = REPO_ROOT,
    run_dom_checks: bool = False,
    dom_task_ids: Sequence[str] = ("ui_01_doc_triage", "ui_02_roofline_autopsy"),
) -> CorpusValidationReport:
    """Validate manifest completeness, disk parity, evidence coverage, and calibration separation."""
    manifest_path = corpus_dir / MANIFEST_FILENAME
    errors: list[str] = []
    missing: list[str] = []
    evidence_failures: list[str] = []

    if not manifest_path.exists():
        return CorpusValidationReport(
            ok=False,
            total_candidates=0,
            baseline_count=0,
            errors=[f"Manifest not found: {manifest_path}"],
        )

    candidates = load_candidates(manifest_path)
    by_id = {c.candidate_id: c for c in candidates}

    baseline_found = 0
    for task in TASKS:
        for profile in BASELINE_PROFILES:
            cid = f"{task.task_id}__{profile}"
            cand = by_id.get(cid)
            fpath = artifact_file_path(corpus_dir, task, profile)
            if cand is None:
                missing.append(f"manifest:{cid}")
                continue
            if not fpath.exists():
                missing.append(f"disk:{fpath}")
                continue
            baseline_found += 1
            disk_text = fpath.read_text(encoding="utf-8")
            if disk_text != cand.content:
                errors.append(f"Manifest/disk mismatch for {cid}")
            if cand.track != task.track or cand.task_id != task.task_id or cand.profile != profile:
                errors.append(f"Schema field mismatch for {cid}")

            # Craft profiles must include every required domain evidence string and respect word limits.
            if profile in ("craft_authored", "craft_minimal"):
                low = cand.content.lower()
                for ev in task.required_evidence:
                    if ev.lower() not in low:
                        evidence_failures.append(f"{cid}: missing required evidence {ev!r}")
                if task.track == "prose" and task.max_words is not None:
                    tel = analyze_prose(cand.content)
                    if tel.word_count > task.max_words:
                        errors.append(
                            f"{cid}: word_count={tel.word_count} exceeds max_words={task.max_words}"
                        )

    if missing:
        errors.append(f"Missing {len(missing)} required baseline artifacts")
    if evidence_failures:
        errors.append(f"{len(evidence_failures)} required-evidence checks failed")

    # Prose calibration separation across all 7 prose tasks x 4 profiles = 28 artifacts.
    prose_scores: dict[str, list[float]] = {p: [] for p in BASELINE_PROFILES}
    for task in get_tasks("prose"):
        per_task: dict[str, float] = {}
        for profile in BASELINE_PROFILES:
            cand = by_id.get(f"{task.task_id}__{profile}")
            if cand is None:
                continue
            tel = analyze_prose(cand.content)
            prose_scores[profile].append(tel.slop_index)
            per_task[profile] = tel.slop_index
        if len(per_task) == len(BASELINE_PROFILES):
            if not (per_task["craft_authored"] < per_task["borderline_decoy"] < per_task["slop_control"]):
                errors.append(f"Prose separation failed on {task.task_id}: {per_task}")
            if not (per_task["craft_minimal"] < per_task["borderline_decoy"] < per_task["slop_control"]):
                errors.append(f"Minimal prose separation failed on {task.task_id}: {per_task}")

    prose_means = {
        p: round(mean(vals), 2) for p, vals in prose_scores.items() if vals
    }
    if len(prose_means) == len(BASELINE_PROFILES):
        if prose_means["craft_authored"] >= 15.0:
            errors.append(f"mean slop_index(craft_authored)={prose_means['craft_authored']} >= 15")
        if prose_means["craft_minimal"] >= 15.0:
            errors.append(f"mean slop_index(craft_minimal)={prose_means['craft_minimal']} >= 15")
        if prose_means["slop_control"] <= 65.0:
            errors.append(f"mean slop_index(slop_control)={prose_means['slop_control']} <= 65")
        if not (prose_means["craft_authored"] < prose_means["borderline_decoy"] < prose_means["slop_control"]):
            errors.append(f"Prose mean ordering failed: {prose_means}")

    dom_summary: dict[str, dict[str, Any]] = {}
    if run_dom_checks:
        from anti_slop_bench.dom_capture import capture_html_telemetry

        for tid in dom_task_ids:
            task = TASKS_BY_ID[tid]
            if task.track != "ui":
                continue
            per_prof_slop: dict[str, float] = {}
            for profile in BASELINE_PROFILES:
                cid = f"{tid}__{profile}"
                cand = by_id.get(cid)
                if cand is None:
                    continue
                tel_map = capture_html_telemetry(cand.content)
                desk, mob = tel_map["desktop"], tel_map["mobile"]
                mean_slop = round((desk.dom_slop_index + mob.dom_slop_index) / 2.0, 2)
                per_prof_slop[profile] = mean_slop
                dom_summary[cid] = {
                    "desktop_slop": desk.dom_slop_index,
                    "mobile_slop": mob.dom_slop_index,
                    "mean_slop": mean_slop,
                    "mobile_overflow_px": mob.horizontal_overflow_px,
                    "console_errors": desk.console_error_count + mob.console_error_count,
                    "external_requests": desk.external_request_count + mob.external_request_count,
                }
                if profile in ("craft_authored", "craft_minimal"):
                    if mob.horizontal_overflow_px > 0:
                        errors.append(f"{cid}: mobile overflow {mob.horizontal_overflow_px}px")
                    if desk.horizontal_overflow_px > 0:
                        errors.append(f"{cid}: desktop overflow {desk.horizontal_overflow_px}px")
                    if desk.console_error_count + mob.console_error_count > 0:
                        errors.append(f"{cid}: non-zero console errors")
                    if desk.external_request_count + mob.external_request_count > 0:
                        errors.append(f"{cid}: non-zero external requests")
            if "craft_authored" in per_prof_slop and "slop_control" in per_prof_slop:
                if not (per_prof_slop["craft_authored"] < per_prof_slop["slop_control"]):
                    errors.append(f"{tid}: craft_authored DOM slop >= slop_control ({per_prof_slop})")
            if "craft_minimal" in per_prof_slop and "slop_control" in per_prof_slop:
                if not (per_prof_slop["craft_minimal"] < per_prof_slop["slop_control"]):
                    errors.append(f"{tid}: craft_minimal DOM slop >= slop_control ({per_prof_slop})")

    return CorpusValidationReport(
        ok=len(errors) == 0,
        total_candidates=len(candidates),
        baseline_count=baseline_found,
        missing_artifacts=missing,
        evidence_failures=evidence_failures,
        prose_means=prose_means,
        dom_summary=dom_summary,
        errors=errors,
    )


def _system_prompt_for(task: BenchTask) -> str:
    return UI_SYSTEM_PROMPT if task.track == "ui" else PROSE_SYSTEM_PROMPT


def _run_inspect_ai_completion(model_id: str, task: BenchTask) -> str:
    """Lazy inspect_ai model runner hook for live frontier model evaluations."""
    try:
        from inspect_ai.model import ChatMessageSystem, ChatMessageUser, get_model  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "inspect-ai is required for `--runner inspect_ai`. "
            "Install via `uv pip install inspect-ai` or pass `--runner cli --cli-cmd ...`."
        ) from exc

    async def _call() -> str:
        model = get_model(model_id)
        output = await model.generate(
            [
                ChatMessageSystem(content=_system_prompt_for(task)),
                ChatMessageUser(content=task.prompt),
            ]
        )
        return output.completion or ""

    return asyncio.run(_call())


def _run_cli_completion(cli_cmd: str, model_id: str, task: BenchTask) -> str:
    """Run an external CLI generator command receiving task prompt JSON on stdin."""
    formatted = cli_cmd.format(
        model=shlex.quote(model_id),
        task_id=shlex.quote(task.task_id),
        track=shlex.quote(task.track),
    )
    payload = json.dumps(
        {
            "model": model_id,
            "task_id": task.task_id,
            "track": task.track,
            "system": _system_prompt_for(task),
            "prompt": task.prompt,
        }
    )
    proc = subprocess.run(
        formatted,
        input=payload,
        text=True,
        shell=True,
        capture_output=True,
        check=True,
    )
    return proc.stdout


def generate_live_candidates(
    model_id: str,
    *,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    repo_root: Path = REPO_ROOT,
    track: Track | None = None,
    task_ids: Sequence[str] | None = None,
    profile: str = "live_model",
    runner: str = "inspect_ai",
    cli_cmd: str | None = None,
    generate_fn: Callable[[BenchTask, str], str] | None = None,
) -> list[CandidateArtifact]:
    """Generate live model candidates and upsert them into manifest.jsonl with the exact same schema."""
    selected_tasks = get_tasks(track)
    if task_ids:
        wanted = set(task_ids)
        selected_tasks = [t for t in selected_tasks if t.task_id in wanted]
    if not selected_tasks:
        raise ValueError("No benchmark tasks matched the requested track/task_ids filter.")

    model_slug = slugify_id(model_id)
    generated: list[CandidateArtifact] = []

    for task in selected_tasks:
        if generate_fn is not None:
            raw_out = generate_fn(task, model_id)
        elif runner == "inspect_ai":
            raw_out = _run_inspect_ai_completion(model_id, task)
        elif runner == "cli":
            if not cli_cmd:
                raise ValueError("--cli-cmd is required when --runner cli is selected.")
            raw_out = _run_cli_completion(cli_cmd, model_id, task)
        else:
            raise ValueError(f"Unsupported runner: {runner!r}")

        content = strip_code_fences(raw_out, task.track)
        cid = f"{task.task_id}__{model_slug}"
        meta: dict[str, Any] = {
            "source": f"live_{runner}" if generate_fn is None else "live_callable",
            "is_calibration_control": False,
        }
        if task.track == "prose":
            tel = analyze_prose(content)
            meta["word_count"] = tel.word_count
            meta["slop_index"] = tel.slop_index

        generated.append(
            CandidateArtifact(
                candidate_id=cid,
                task_id=task.task_id,
                track=task.track,
                model_id=model_id,
                profile=profile,
                content=content,
                metadata=meta,
            )
        )

    upsert_candidates(generated, corpus_dir, repo_root=repo_root)
    return generated


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m anti_slop_bench.generate",
        description="Sync, validate, or extend the anti-slop-bench candidate corpus.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sync = sub.add_parser("sync", help="Rebuild manifest.jsonl from standalone corpus files.")
    p_sync.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    p_sync.add_argument("--drop-live", action="store_true", help="Drop non-baseline entries from manifest.")

    p_val = sub.add_parser("validate", help="Validate corpus completeness and calibration separation.")
    p_val.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    p_val.add_argument("--dom-checks", action="store_true", help="Run serial Playwright DOM telemetry checks.")
    p_val.add_argument(
        "--dom-tasks",
        nargs="+",
        default=["ui_01_doc_triage", "ui_02_roofline_autopsy"],
        help="UI task IDs to capture when --dom-checks is enabled.",
    )
    p_val.add_argument("--json", action="store_true", help="Emit validation report as JSON.")

    p_gen = sub.add_parser("generate", help="Generate live candidates for a model and append to manifest.")
    p_gen.add_argument("--model", required=True, help="Model ID (e.g. gemini-4-neon, gpt-6.3-astra, mockllm/model).")
    p_gen.add_argument("--profile", default="live_model", help="Candidate profile label (default: live_model).")
    p_gen.add_argument("--track", choices=["ui", "prose"], default=None)
    p_gen.add_argument("--tasks", nargs="+", default=None, help="Optional subset of task IDs.")
    p_gen.add_argument("--runner", choices=["inspect_ai", "cli"], default="inspect_ai")
    p_gen.add_argument("--cli-cmd", default=None, help="Command template for --runner cli (receives prompt JSON on stdin).")
    p_gen.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "sync":
        out = sync_manifest(args.corpus_dir, preserve_live=not args.drop_live)
        rows = read_jsonl(out)
        print(f"Synced {len(rows)} candidates -> {out}")
        return 0

    if args.command == "validate":
        report = validate_corpus(
            args.corpus_dir,
            run_dom_checks=args.dom_checks,
            dom_task_ids=args.dom_tasks,
        )
        if args.json:
            print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        else:
            status = "PASS" if report.ok else "FAIL"
            print(
                f"[{status}] candidates={report.total_candidates} "
                f"baseline={report.baseline_count}/60 prose_means={report.prose_means}"
            )
            if report.dom_summary:
                for cid, stats in sorted(report.dom_summary.items()):
                    print(
                        f"  DOM {cid}: mean={stats['mean_slop']} "
                        f"(desk={stats['desktop_slop']}, mob={stats['mobile_slop']}, "
                        f"mob_overflow={stats['mobile_overflow_px']}px)"
                    )
            for err in report.errors:
                print(f"  ERROR: {err}", file=sys.stderr)
        return 0 if report.ok else 1

    if args.command == "generate":
        generated = generate_live_candidates(
            args.model,
            corpus_dir=args.corpus_dir,
            track=args.track,
            task_ids=args.tasks,
            profile=args.profile,
            runner=args.runner,
            cli_cmd=args.cli_cmd,
        )
        print(f"Generated and upserted {len(generated)} candidates for model={args.model}")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
