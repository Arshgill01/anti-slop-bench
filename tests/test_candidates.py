"""Verification tests for the 60-artifact candidate corpus and generation harness."""

from __future__ import annotations

from pathlib import Path
from statistics import mean

from anti_slop_bench.dom_capture import capture_html_telemetry
from anti_slop_bench.generate import (
    BASELINE_PROFILES,
    DEFAULT_CORPUS_DIR,
    MANIFEST_FILENAME,
    REPO_ROOT,
    generate_live_candidates,
    load_candidates,
    main as generate_main,
    validate_corpus,
)
from anti_slop_bench.prose_detectors import analyze_prose
from anti_slop_bench.schema import CandidateArtifact
from anti_slop_bench.tasks_catalog import TASKS, get_tasks


def test_corpus_has_60_artifacts_and_valid_evidence():
    manifest_path = DEFAULT_CORPUS_DIR / MANIFEST_FILENAME
    assert manifest_path.exists()

    candidates = load_candidates(manifest_path)
    assert len(candidates) >= 60

    by_id = {c.candidate_id: c for c in candidates}
    assert len(by_id) == len(candidates)

    for task in TASKS:
        seen_contents: dict[str, str] = {}
        for profile in BASELINE_PROFILES:
            cid = f"{task.task_id}__{profile}"
            assert cid in by_id, f"Missing {cid} from manifest.jsonl"
            art = by_id[cid]
            assert isinstance(art, CandidateArtifact)
            assert art.task_id == task.task_id
            assert art.track == task.track
            assert art.profile == profile
            assert art.artifact_path is not None

            disk_path = REPO_ROOT / art.artifact_path
            assert disk_path.exists(), f"Standalone file missing: {disk_path}"
            assert disk_path.read_text(encoding="utf-8") == art.content
            seen_contents[profile] = art.content

            if profile in ("craft_authored", "craft_minimal"):
                low = art.content.lower()
                for ev in task.required_evidence:
                    assert ev.lower() in low, f"{cid} missing required evidence {ev!r}"
                if task.track == "ui":
                    assert "<!DOCTYPE html>" in art.content
                    assert "<script>" in art.content
                elif task.max_words is not None:
                    assert analyze_prose(art.content).word_count <= task.max_words

        # Craft authored and craft minimal must be materially distinct artifacts.
        assert seen_contents["craft_authored"] != seen_contents["craft_minimal"]
        if task.track == "ui":
            arch_a = by_id[f"{task.task_id}__craft_authored"].metadata.get("layout_archetype")
            arch_m = by_id[f"{task.task_id}__craft_minimal"].metadata.get("layout_archetype")
            assert arch_a and arch_m and arch_a != arch_m


def test_prose_corpus_calibration_separation():
    prose_candidates = {c.candidate_id: c for c in load_candidates(track="prose")}
    prose_tasks = get_tasks("prose")
    assert len(prose_tasks) == 7

    scores: dict[str, list[float]] = {p: [] for p in BASELINE_PROFILES}
    for task in prose_tasks:
        per_task: dict[str, float] = {}
        for profile in BASELINE_PROFILES:
            cid = f"{task.task_id}__{profile}"
            tel = analyze_prose(prose_candidates[cid].content)
            scores[profile].append(tel.slop_index)
            per_task[profile] = tel.slop_index

        assert per_task["craft_authored"] < per_task["borderline_decoy"] < per_task["slop_control"]
        assert per_task["craft_minimal"] < per_task["borderline_decoy"] < per_task["slop_control"]

    mean_authored = mean(scores["craft_authored"])
    mean_minimal = mean(scores["craft_minimal"])
    mean_decoy = mean(scores["borderline_decoy"])
    mean_slop = mean(scores["slop_control"])

    assert mean_authored < 15.0
    assert mean_minimal < 15.0
    assert mean_slop > 65.0
    assert mean_authored < mean_decoy < mean_slop
    assert mean_minimal < mean_decoy < mean_slop


def test_ui_representative_dom_telemetry_separation():
    """Run real serial Playwright captures on 2 representative UI tasks x 4 profiles (8 captures)."""
    ui_candidates = {c.candidate_id: c for c in load_candidates(track="ui")}
    representative_tasks = ("ui_01_doc_triage", "ui_02_roofline_autopsy")

    for task_id in representative_tasks:
        mean_slop_by_profile: dict[str, float] = {}
        for profile in BASELINE_PROFILES:
            cid = f"{task_id}__{profile}"
            tel = capture_html_telemetry(ui_candidates[cid].content)
            desk, mob = tel["desktop"], tel["mobile"]
            mean_slop_by_profile[profile] = (desk.dom_slop_index + mob.dom_slop_index) / 2.0

            assert desk.console_error_count == 0
            assert mob.console_error_count == 0
            assert desk.external_request_count == 0
            assert mob.external_request_count == 0
            assert desk.broken_image_count == 0
            assert mob.broken_image_count == 0

            if profile in ("craft_authored", "craft_minimal"):
                assert desk.horizontal_overflow_px == 0
                assert mob.horizontal_overflow_px == 0
                assert desk.dom_slop_index <= 10.0
                assert mob.dom_slop_index <= 10.0
                assert desk.interactive_control_count >= 1
            elif profile == "slop_control":
                assert mob.horizontal_overflow_px > 0
                assert len(mob.buzzword_hits) >= 3
                assert mob.emoji_count >= 3
                assert mob.dom_slop_index >= 60.0

        assert (
            mean_slop_by_profile["craft_authored"]
            < mean_slop_by_profile["borderline_decoy"]
            < mean_slop_by_profile["slop_control"]
        )
        assert (
            mean_slop_by_profile["craft_minimal"]
            < mean_slop_by_profile["borderline_decoy"]
            < mean_slop_by_profile["slop_control"]
        )


def test_validate_corpus_and_live_generation_hook(tmp_path: Path):
    report = validate_corpus(DEFAULT_CORPUS_DIR, run_dom_checks=False)
    assert report.ok is True
    assert report.baseline_count == 60
    assert report.missing_artifacts == []
    assert report.evidence_failures == []

    assert generate_main(["validate"]) == 0

    # Test offline live-generation hook in an isolated temp corpus directory.
    def _mock_gen(task, model_id: str) -> str:
        if task.track == "ui":
            return (
                "```html\n<!DOCTYPE html><html><body>"
                f"<button>{task.task_id} {model_id}</button>"
                "</body></html>\n```"
            )
        return f"Concrete test output for `{task.task_id}` from `{model_id}` hitting 2.03x and 3.47x on $383 (0.50%)."

    generated = generate_live_candidates(
        "gemini-4-neon",
        corpus_dir=tmp_path,
        repo_root=tmp_path,
        task_ids=["ui_01_doc_triage", "prose_01_kernel_x_post"],
        profile="frontier_live",
        generate_fn=_mock_gen,
    )
    assert len(generated) == 2

    loaded = load_candidates(tmp_path / MANIFEST_FILENAME)
    assert len(loaded) == 2
    by_id = {c.candidate_id: c for c in loaded}
    assert "ui_01_doc_triage__gemini-4-neon" in by_id
    assert "prose_01_kernel_x_post__gemini-4-neon" in by_id
    assert by_id["ui_01_doc_triage__gemini-4-neon"].content.startswith("<!DOCTYPE html>")
    assert (tmp_path / by_id["ui_01_doc_triage__gemini-4-neon"].artifact_path).exists()
    assert (tmp_path / by_id["prose_01_kernel_x_post__gemini-4-neon"].artifact_path).exists()
