#!/usr/bin/env python3
"""End-to-end 60-artifact corpus evaluation: Playwright DOM + prose telemetry -> blind pairwise ELO -> report."""

from __future__ import annotations

import argparse
import hashlib
import tempfile
from collections import defaultdict
from pathlib import Path

from anti_slop_bench.dom_capture import capture_html_telemetry
from anti_slop_bench.judge import (
    PairwiseCandidate,
    TelemetryCalibratedJudge,
    load_rubric_contract,
    run_round_robin_pairwise,
)
from anti_slop_bench.prose_detectors import analyze_prose
from anti_slop_bench.report import main as report_main
from anti_slop_bench.schema import read_jsonl, write_jsonl
from anti_slop_bench.tasks_catalog import TASKS_BY_ID


def main() -> int:
    p = argparse.ArgumentParser(description="Run full 60-artifact anti-slop-bench corpus evaluation")
    p.add_argument("--manifest", type=Path, default=Path("artifacts/candidates/manifest.jsonl"))
    p.add_argument("--out-dir", type=Path, default=Path("artifacts/results"))
    p.add_argument("--bootstrap", type=int, default=1000)
    args = p.parse_args()

    rows = read_jsonl(args.manifest)
    if not rows:
        raise SystemExit(f"Empty manifest: {args.manifest}")

    contract = load_rubric_contract()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(r)

    judges = [
        TelemetryCalibratedJudge(judge_id="telemetry_strict_v1", tie_margin=1.5, contract=contract),
        TelemetryCalibratedJudge(
            judge_id="telemetry_wide_tie_v1",
            tie_margin=4.0,
            first_slot_bias_bonus=0.8,
            contract=contract,
        ),
    ]

    verdict_rows: list[dict] = []
    rubric_rows: list[dict] = []
    telemetry_rows: list[dict] = []

    with tempfile.TemporaryDirectory(prefix="asb_eval_caps_") as cap_tmp:
        cap_dir = Path(cap_tmp)
        for task_id in sorted(by_task.keys()):
            task = TASKS_BY_ID[task_id]
            task_rows = sorted(by_task[task_id], key=lambda x: x["model_id"])
            candidates: list[PairwiseCandidate] = []

            for r in task_rows:
                model_id = r["model_id"]
                content = r["content"]
                if task.track == "ui":
                    anon = hashlib.sha256(f"{task_id}:{model_id}".encode()).hexdigest()[:12]
                    tels = capture_html_telemetry(content, screenshot_dir=cap_dir, prefix=f"cap_{anon}")
                    d_desk = tels["desktop"]
                    d_mob = tels["mobile"]
                    cand = PairwiseCandidate(
                        candidate_id=model_id,
                        model_id=model_id,
                        profile=r["profile"],
                        desktop_screenshot=d_desk.screenshot_path,
                        mobile_screenshot=d_mob.screenshot_path,
                        dom_desktop=d_desk,
                        dom_mobile=d_mob,
                    )
                    telemetry_rows.append(
                        {
                            "task_id": task_id,
                            "track": "ui",
                            "model_id": model_id,
                            "dom_slop_index": round((d_desk.dom_slop_index + d_mob.dom_slop_index) / 2.0, 2),
                            "desktop_overflow_px": d_desk.horizontal_overflow_px,
                            "mobile_overflow_px": d_mob.horizontal_overflow_px,
                        }
                    )
                else:
                    ptel = analyze_prose(content)
                    cand = PairwiseCandidate(
                        candidate_id=model_id,
                        model_id=model_id,
                        profile=r["profile"],
                        content=content,
                        prose_telemetry=ptel,
                    )
                    telemetry_rows.append(
                        {
                            "task_id": task_id,
                            "track": "prose",
                            "model_id": model_id,
                            "slop_index": ptel.slop_index,
                            "word_count": ptel.word_count,
                        }
                    )
                candidates.append(cand)

            for judge in judges:
                for cand in candidates:
                    rscore = judge.score_candidate(task, cand)
                    rubric_rows.append(rscore.to_dict())
                verdicts = run_round_robin_pairwise(
                    task,
                    candidates,
                    judge,
                    contract=contract,
                    verify_blindness=True,
                )
                for v in verdicts:
                    vd = v.to_dict()
                    vd["track"] = task.track
                    verdict_rows.append(vd)

            print(f"[evaluated] {task_id} ({task.track}): {len(candidates)} candidates x {len(judges)} judges", flush=True)

    verdicts_path = args.out_dir / "verdicts.jsonl"
    rubrics_path = args.out_dir / "rubrics.jsonl"
    telemetry_path = args.out_dir / "telemetry.jsonl"
    html_path = args.out_dir / "leaderboard.html"
    md_path = args.out_dir / "leaderboard.md"

    write_jsonl(verdicts_path, verdict_rows)
    write_jsonl(rubrics_path, rubric_rows)
    write_jsonl(telemetry_path, telemetry_rows)

    rc = report_main(
        [
            "--verdicts",
            str(verdicts_path),
            "--rubrics",
            str(rubrics_path),
            "--telemetry",
            str(telemetry_path),
            "--html",
            str(html_path),
            "--md",
            str(md_path),
            "--bootstrap",
            str(args.bootstrap),
            "--seed",
            "42",
            "--title",
            "anti-slop-bench — 60-Artifact Baseline Leaderboard",
        ]
    )
    if rc != 0:
        raise SystemExit(rc)

    print("\n=== MARKDOWN LEADERBOARD ===")
    print(md_path.read_text(encoding="utf-8"))

    # Self-test the generated leaderboard with Playwright DOM telemetry
    self_tel = capture_html_telemetry(html_path.read_text(encoding="utf-8"))
    for vp, t in self_tel.items():
        print(
            f"[report self-test {vp:7s}] slop={t.dom_slop_index} overflow={t.horizontal_overflow_px}px "
            f"ext_req={t.external_request_count} console_err={t.console_error_count}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
