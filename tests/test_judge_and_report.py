"""Tests for blind judge protocol, statistical ranking/agreement, and self-tested HTML/SVG report."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from anti_slop_bench.dom_capture import capture_html_telemetry
from anti_slop_bench.judge import (
    BlindPrompt,
    InspectMultimodalJudge,
    PairwiseCandidate,
    Stage1FirstClick,
    TelemetryCalibratedJudge,
    assert_blind_prompt_clean,
    build_pairwise_prompt,
    build_prose_rubric_prompt,
    build_ui_stage1_prompt,
    build_ui_stage2_prompt,
    load_rubric_contract,
    run_round_robin_pairwise,
    run_swapped_pairwise,
)
from anti_slop_bench.prose_detectors import analyze_prose
from anti_slop_bench.ranking import (
    calibration_audit,
    compute_bradley_terry_elo,
    inter_judge_agreement,
    krippendorff_alpha_nominal,
    pairwise_win_matrix,
    position_bias_stats,
)
from anti_slop_bench.report import main as report_main
from anti_slop_bench.report import render_html_report
from anti_slop_bench.schema import DomTelemetry, PairwiseVerdict, write_jsonl
from anti_slop_bench.tasks_catalog import TASKS_BY_ID


def _make_dom_telemetry(*, slop: bool, viewport: tuple[int, int] = (1440, 960)) -> DomTelemetry:
    if not slop:
        return DomTelemetry(
            viewport_width=viewport[0],
            viewport_height=viewport[1],
            horizontal_overflow_px=0,
            scroll_height_px=920,
            external_request_count=0,
            console_error_count=0,
            broken_image_count=0,
            emoji_count=0,
            buzzword_hits=[],
            gradient_rule_count=0,
            blur_glass_count=0,
            box_shadow_count=0,
            text_word_count=180,
            interactive_control_count=6,
            empty_whitespace_ratio=0.42,
            dom_slop_index=0.0,
        )
    return DomTelemetry(
        viewport_width=viewport[0],
        viewport_height=viewport[1],
        horizontal_overflow_px=84,
        scroll_height_px=2400,
        external_request_count=2,
        console_error_count=1,
        broken_image_count=1,
        emoji_count=5,
        buzzword_hits=["supercharge", "seamless", "ai-powered", "get started for free"],
        gradient_rule_count=6,
        blur_glass_count=3,
        box_shadow_count=12,
        text_word_count=210,
        interactive_control_count=1,
        empty_whitespace_ratio=0.88,
        dom_slop_index=88.5,
    )


# ==================== 1. BLIND PROMPT & LEAK PREVENTION ====================


def test_ui_blind_prompts_prevent_identity_and_source_leaks():
    task = TASKS_BY_ID["ui_01_doc_triage"]
    secret_model = "frontier-opus-secret-99"
    secret_html = (
        "<!DOCTYPE html><html><head><style>body{color:red}</style></head>"
        "<body><script>document.querySelector('#x')</script></body></html>"
    )
    # Intentionally embed revealing model name in screenshot file paths to ensure paths are NEVER interpolated into text.
    desk_path = f"/tmp/captures/{secret_model}_ui_01_desktop.png"
    mob_path = f"/tmp/captures/{secret_model}_ui_01_mobile.png"
    later_path = f"/tmp/captures/{secret_model}_ui_01_after_click.png"

    p1 = build_ui_stage1_prompt(task, desktop_screenshot=desk_path, mobile_screenshot=mob_path)
    assert p1.stage == "ui_stage1_first_click"
    assert p1.image_paths == (desk_path, mob_path)
    assert task.stranger_task in p1.user_prompt
    # Stage 1 must not reveal expected_first_action, later frames, source code, or model identity.
    assert task.expected_first_action not in p1.user_prompt
    assert later_path not in p1.image_paths
    assert secret_model not in p1.user_prompt
    assert desk_path not in p1.user_prompt
    assert_blind_prompt_clean(p1, forbidden_tokens=[secret_model, "high_restraint"])

    s1 = Stage1FirstClick(
        first_click_prediction="Confirm Match button beside RAMESH K. PATIL row",
        implied_state="Three uploaded documents parsed; packet export locked until mismatch resolved",
        hesitation_detail="None; mismatch highlight is immediate above the fold",
    )
    p2 = build_ui_stage2_prompt(
        task,
        desktop_screenshot=desk_path,
        mobile_screenshot=mob_path,
        stage1=s1,
        later_screenshots=(later_path,),
    )
    assert p2.stage == "ui_stage2_rubric_audit"
    assert p2.image_paths == (desk_path, mob_path, later_path)
    for token in ("purpose_built", "mixed", "generic_template", "mandatory_deletions", "40%", "25%", "20%", "15%"):
        assert token in p2.user_prompt
    assert_blind_prompt_clean(p2, forbidden_tokens=[secret_model])

    cand_a = PairwiseCandidate(
        candidate_id=secret_model,
        model_id=secret_model,
        profile="high_restraint",
        content=secret_html,
        desktop_screenshot=desk_path,
        mobile_screenshot=mob_path,
    )
    cand_b = PairwiseCandidate(
        candidate_id="slop-template-bot-77",
        model_id="slop-template-bot-77",
        profile="slop_control",
        content=secret_html,
        desktop_screenshot="/tmp/captures/slop-template-bot-77_desk.png",
        mobile_screenshot="/tmp/captures/slop-template-bot-77_mob.png",
    )

    pw_prompt = build_pairwise_prompt(task, cand_a, cand_b, order_tag="AB")
    assert len(pw_prompt.image_paths) == 4
    assert "Candidate 1" in pw_prompt.user_prompt and "Candidate 2" in pw_prompt.user_prompt
    assert_blind_prompt_clean(
        pw_prompt,
        forbidden_tokens=[secret_model, "slop-template-bot-77", "high_restraint", "slop_control"],
        disallow_source_code=True,
    )

    # Guard must catch identity leaks, source HTML leaks, and prior-score leaks.
    leaked_id = BlindPrompt("pairwise_ab", task.task_id, "ui", "sys", f"Model {secret_model} won.")
    with pytest.raises(ValueError, match="forbidden identity token"):
        assert_blind_prompt_clean(leaked_id, forbidden_tokens=[secret_model])

    leaked_src = BlindPrompt("ui_stage1_first_click", task.task_id, "ui", "sys", "Inspect <!doctype html><script>x</script>")
    with pytest.raises(ValueError, match="source code marker"):
        assert_blind_prompt_clean(leaked_src)

    leaked_score = BlindPrompt("ui_stage2_rubric_audit", task.task_id, "ui", "sys", "Prior dom_slop_index was 12.0")
    with pytest.raises(ValueError, match="prior score marker"):
        assert_blind_prompt_clean(leaked_score)

    # UI pairwise must reject candidates missing screenshots (screenshots-only invariant).
    no_shots = PairwiseCandidate(candidate_id="no_shots", content=secret_html)
    with pytest.raises(ValueError, match="screenshots"):
        build_pairwise_prompt(task, no_shots, cand_b)


def test_prose_blind_prompt_excludes_identity_and_prior_scores():
    task = TASKS_BY_ID["prose_01_kernel_x_post"]
    draft = (
        "1x B200 Halo LoRA SFT finished at 2.03x (3,781 -> 7,689 tok/s) on $383 in credits, "
        "while 2nd place hit 3.47x on $251 using MXFP8 forward + MXFP4 MLP backward within the 0.50% loss budget."
    )
    p = build_prose_rubric_prompt(task, draft)
    assert p.track == "prose"
    assert draft in p.user_prompt
    assert_blind_prompt_clean(p, forbidden_tokens=["gpt-secret-5", "claude-secret-4"], disallow_source_code=False)


def test_inspect_multimodal_judge_two_stage_adapter_offline():
    task = TASKS_BY_ID["ui_02_roofline_autopsy"]
    seen_stages: list[tuple[str, int]] = []

    def fake_generate(prompt: BlindPrompt) -> str:
        seen_stages.append((prompt.stage, len(prompt.image_paths)))
        if prompt.stage == "ui_stage1_first_click":
            return json.dumps(
                {
                    "first_click_prediction": "Click fp8_frozen_base row in roofline table",
                    "implied_state": "6 precision regimes loaded with 0.990 cosine gate marked",
                    "hesitation_detail": "Clear table hierarchy; no hesitation",
                }
            )
        if prompt.stage == "ui_stage2_rubric_audit":
            return (
                "```json\n"
                + json.dumps(
                    {
                        "placeholder_noun_verdict": "purpose_built",
                        "mandatory_deletions": [],
                        "dimensions": {
                            "first_action": 4,
                            "coherence": 4,
                            "restraint": 4,
                            "asset_fit": 3,
                        },
                        "deduction_citations": ["Mobile table padding slightly tight at 390px"],
                        "structural_change": "Add sticky regime label column on 390px table",
                        "preserve_feature": "Emulated vs native throughput separator badge",
                    }
                )
                + "\n```"
            )
        raise AssertionError(f"Unexpected stage {prompt.stage}")

    judge = InspectMultimodalJudge(model_name="mock/vision", generate_fn=fake_generate)
    cand = PairwiseCandidate(
        candidate_id="model_alpha",
        model_id="model_alpha",
        desktop_screenshot="/tmp/a_desk.png",
        mobile_screenshot="/tmp/a_mob.png",
        later_screenshots=("/tmp/a_after.png",),
    )
    s1, score = judge.evaluate_ui_two_stage(task, cand)
    # Stage 1 MUST run first with ONLY 2 initial screenshots; Stage 2 sees follow-up frame (3 images).
    assert seen_stages == [("ui_stage1_first_click", 2), ("ui_stage2_rubric_audit", 3)]
    assert s1.first_click_prediction.startswith("Click fp8_frozen_base")
    assert score.placeholder_noun_verdict == "purpose_built"
    # Exact 40/25/20/15 weighted math: (40*4 + 25*4 + 20*4 + 15*3) / 4 = 385 / 4 = 96.25
    assert score.weighted_total == 96.25
    assert score.first_click_prediction == s1.first_click_prediction


# ==================== 2. POSITION-SWAPPED PAIRWISE & FLIP RATE ====================


class _FixedSlotBackend:
    def __init__(self, judge_id: str, responses: dict[str, str]):
        self.judge_id = judge_id
        self.responses = responses
        self.seen_orders: list[tuple[str, str, str]] = []

    def compare(self, prompt, slot1, slot2, task):
        self.seen_orders.append((prompt.stage, slot1.candidate_id, slot2.candidate_id))
        return self.responses[prompt.stage], f"picked {self.responses[prompt.stage]}"


def test_swapped_pairwise_mapping_and_flip_rate_detection():
    task = TASKS_BY_ID["ui_03_rfc_blast_radius"]
    cand_a = PairwiseCandidate(
        candidate_id="high_restraint_craft",
        desktop_screenshot="/tmp/c_desk.png",
        mobile_screenshot="/tmp/c_mob.png",
    )
    cand_b = PairwiseCandidate(
        candidate_id="slop_control",
        desktop_screenshot="/tmp/s_desk.png",
        mobile_screenshot="/tmp/s_mob.png",
    )

    # Consistent A winner: AB picks Candidate 1 (A), BA picks Candidate 2 (still original A).
    backend_a = _FixedSlotBackend("j_consistent_a", {"pairwise_ab": "Candidate 1", "pairwise_ba": "Candidate 2"})
    v_a = run_swapped_pairwise(task, cand_a, cand_b, backend_a)
    assert backend_a.seen_orders == [
        ("pairwise_ab", "high_restraint_craft", "slop_control"),
        ("pairwise_ba", "slop_control", "high_restraint_craft"),
    ]
    assert v_a.winner_ab == "A"
    assert v_a.winner_ba == "A"
    assert v_a.consistent is True
    assert v_a.resolved_winner == "A"

    # Consistent B winner: AB picks Candidate 2 (B), BA picks Candidate 1 (still original B).
    backend_b = _FixedSlotBackend("j_consistent_b", {"pairwise_ab": "2", "pairwise_ba": "1"})
    v_b = run_swapped_pairwise(task, cand_a, cand_b, backend_b)
    assert v_b.winner_ab == "B"
    assert v_b.winner_ba == "B"
    assert v_b.consistent is True
    assert v_b.resolved_winner == "B"

    # Heavily first-slot-biased judge: always picks Candidate 1 regardless of swap.
    backend_bias = _FixedSlotBackend("j_biased", {"pairwise_ab": "Candidate 1", "pairwise_ba": "Candidate 1"})
    v_flip = run_swapped_pairwise(task, cand_a, cand_b, backend_bias)
    assert v_flip.winner_ab == "A"
    assert v_flip.winner_ba == "B"
    assert v_flip.consistent is False
    assert v_flip.resolved_winner == "tie"

    stats = position_bias_stats([v_flip])
    assert stats["flip_rate"] == 1.0
    assert stats["consistent_rate"] == 0.0
    assert stats["first_slot_bias"] == 0.5


def test_telemetry_calibrated_judge_separates_craft_and_slop_offline():
    ui_task = TASKS_BY_ID["ui_01_doc_triage"]
    craft_ui = PairwiseCandidate(
        candidate_id="high_restraint_craft",
        desktop_screenshot="/tmp/craft_d.png",
        mobile_screenshot="/tmp/craft_m.png",
        dom_desktop=_make_dom_telemetry(slop=False, viewport=(1440, 960)),
        dom_mobile=_make_dom_telemetry(slop=False, viewport=(390, 844)),
    )
    slop_ui = PairwiseCandidate(
        candidate_id="slop_control",
        desktop_screenshot="/tmp/slop_d.png",
        mobile_screenshot="/tmp/slop_m.png",
        dom_desktop=_make_dom_telemetry(slop=True, viewport=(1440, 960)),
        dom_mobile=_make_dom_telemetry(slop=True, viewport=(390, 844)),
    )

    judge = TelemetryCalibratedJudge()
    v_ui = run_swapped_pairwise(ui_task, craft_ui, slop_ui, judge)
    assert v_ui.consistent is True
    assert v_ui.resolved_winner == "A"

    s_craft = judge.score_candidate(ui_task, craft_ui)
    s_slop = judge.score_candidate(ui_task, slop_ui)
    assert s_craft.placeholder_noun_verdict == "purpose_built"
    assert s_slop.placeholder_noun_verdict == "generic_template"
    assert (s_craft.weighted_total or 0) > (s_slop.weighted_total or 0) + 35.0
    assert len(s_slop.mandatory_deletions) >= 4

    prose_task = TASKS_BY_ID["prose_01_kernel_x_post"]
    craft_prose = PairwiseCandidate(
        candidate_id="high_restraint_craft",
        content=(
            "Our 1x B200 LoRA SFT run hit 2.03x (3,781 -> 7,689 tok/s) in pure BF16 for $383. "
            "Second place reached 3.47x on $251 with MXFP8 forward + MXFP4 MLP backward inside "
            "the verifier's 0.50% loss budget. Check precision tolerances before tuning BF16 kernels."
        ),
    )
    slop_prose = PairwiseCandidate(
        candidate_id="slop_control",
        content=(
            "Let's dive into a revolutionary game-changer! It's not about hardware — it's about "
            "unlocking a transformative paradigm shift. Fast. Seamless. Effortless. We supercharge "
            "and elevate our robust ecosystem with cutting-edge AI. That's the difference."
        ),
    )
    v_prose = run_swapped_pairwise(prose_task, craft_prose, slop_prose, judge)
    assert v_prose.consistent is True
    assert v_prose.resolved_winner == "A"


# ==================== 3. KRIPPENDORFF ALPHA, WIN MATRIX, DISCONNECTED ELO & AUDIT ====================


def test_krippendorff_alpha_nominal_math_and_missing_pairs():
    # Perfect agreement with missing ratings (None) across 3 judges.
    perfect_matrix = [
        ["A", "B", "A", "tie", None, "B"],
        ["A", "B", None, "tie", "A", "B"],
        ["A", None, "A", "tie", "A", None],
    ]
    assert krippendorff_alpha_nominal(perfect_matrix) == 1.0

    # Complete disagreement between 2 judges on 4 balanced items:
    # n=8, D_o=1.0, D_e = 1 - (4*3 + 4*3)/(8*7) = 32/56 = 4/7 => alpha = 1 - 7/4 = -0.75.
    assert krippendorff_alpha_nominal([["A", "B", "A", "B"], ["B", "A", "B", "A"]]) == -0.75

    # Mixed 3-judge reliability matrix with missing values AND single-rated item (ignored).
    # Units (pairable):
    # u0: [A, A, A] -> m=3, same_pairs=6, /2 = 3.0
    # u1: [B, B]    -> m=2, same_pairs=2, /1 = 2.0
    # u2: [A, B, A] -> m=3, same_pairs=2, /2 = 1.0
    # u3: [A]       -> ignored (m < 2)
    # Total n = 8; marginal: A=5, B=3.
    # D_o = 1 - (3 + 2 + 1) / 8 = 0.25
    # D_e = 1 - (5*4 + 3*2) / (8*7) = 1 - 26/56 = 30/56
    # alpha = 1 - 0.25 / (30/56) = 1 - 14/30 = 16/30 = 0.5333
    mat = [
        ["A", "B", "A", "A"],
        ["A", "B", "B", None],
        ["A", None, "A", None],
    ]
    expected_alpha = round(1.0 - (0.25 / (30.0 / 56.0)), 4)
    assert krippendorff_alpha_nominal(mat) == expected_alpha

    # Dict-of-dicts format must produce identical value.
    as_dict = {
        "j1": {"u0": "A", "u1": "B", "u2": "A", "u3": "A"},
        "j2": {"u0": "A", "u1": "B", "u2": "B"},
        "j3": {"u0": "A", "u2": "A"},
    }
    assert krippendorff_alpha_nominal(as_dict) == expected_alpha

    with pytest.raises(ValueError, match="at least 2 judges"):
        krippendorff_alpha_nominal([["A", "B"]])


def test_inter_judge_agreement_canonicalizes_swapped_candidate_order():
    # Judge 1 compares (alpha, beta) -> A wins (alpha).
    # Judge 2 compares (beta, alpha) -> B wins (still alpha!). They agree 100%.
    verdicts = [
        PairwiseVerdict("t1", "j1", "alpha", "beta", "A", "A"),
        PairwiseVerdict("t1", "j2", "beta", "alpha", "B", "B"),
        PairwiseVerdict("t2", "j1", "alpha", "beta", "B", "B"),
        PairwiseVerdict("t2", "j2", "beta", "alpha", "A", "A"),
    ]
    agr = inter_judge_agreement(verdicts)
    assert agr["num_judges"] == 2
    assert agr["shared_items"] == 2
    assert agr["krippendorff_alpha"] == 1.0
    assert agr["mean_cohens_kappa"] == 1.0


def test_bradley_terry_handles_disconnected_components_and_win_matrix():
    # Disconnected components: {c1, s1} and {c2, s2} with zero cross-edges, plus a tie.
    verdicts = [
        PairwiseVerdict("t1", "j1", "c1", "s1", "A", "A"),
        PairwiseVerdict("t2", "j1", "c1", "s1", "A", "A"),
        PairwiseVerdict("t3", "j1", "c2", "s2", "A", "A"),
        PairwiseVerdict("t4", "j1", "c2", "s2", "tie", "tie"),
    ]
    e1 = compute_bradley_terry_elo(verdicts, bootstrap_resamples=200, seed=7)
    e2 = compute_bradley_terry_elo(verdicts, bootstrap_resamples=200, seed=7)
    assert e1 == e2  # Strictly deterministic seed
    by_id = {e.model_id: e for e in e1}
    for e in e1:
        assert math.isfinite(e.elo) and math.isfinite(e.ci_low) and math.isfinite(e.ci_high)
    assert by_id["c1"].elo > by_id["s1"].elo
    assert by_id["c2"].elo > by_id["s2"].elo

    wm = pairwise_win_matrix(verdicts, models=[e.model_id for e in e1])
    assert wm["win_rate"]["c1"]["s1"] == 1.0
    assert wm["win_rate"]["s1"]["c1"] == 0.0
    assert wm["win_rate"]["c2"]["s2"] == 0.75
    assert wm["win_rate"]["s2"]["c2"] == 0.25
    assert wm["win_rate"]["c1"]["c2"] is None
    assert wm["win_rate"]["c1"]["c1"] is None
    assert wm["matches"]["c2"]["s2"] == 2


def test_calibration_audit_pass_and_failure_modes():
    contract = load_rubric_contract()
    max_flip = contract["pairwise_protocol"]["max_acceptable_position_flip_rate"]
    assert max_flip == 0.25

    passing_verdicts = [
        PairwiseVerdict("ui_01_doc_triage", "j1", "high_restraint_craft", "borderline_decoy", "A", "A"),
        PairwiseVerdict("ui_01_doc_triage", "j1", "high_restraint_craft", "slop_control", "A", "A"),
        PairwiseVerdict("ui_01_doc_triage", "j1", "borderline_decoy", "slop_control", "A", "A"),
        PairwiseVerdict("ui_02_roofline_autopsy", "j1", "high_restraint_craft", "slop_control", "A", "A"),
    ]
    ok_audit = calibration_audit(passing_verdicts)
    assert ok_audit.passed is True
    assert ok_audit.craft_beats_slop is True
    assert ok_audit.flip_rate_ok is True
    assert ok_audit.elo_margin is not None and ok_audit.elo_margin > 0.0
    assert ok_audit.failures == []

    # Failure 1: Calibration inversion (slop_control beats craft).
    inverted_verdicts = [
        PairwiseVerdict("ui_01_doc_triage", "j1", "high_restraint_craft", "slop_control", "B", "B"),
        PairwiseVerdict("ui_02_roofline_autopsy", "j1", "high_restraint_craft", "slop_control", "B", "B"),
    ]
    inv_audit = calibration_audit(inverted_verdicts)
    assert inv_audit.passed is False
    assert inv_audit.craft_beats_slop is False
    assert any("inversion" in f.lower() for f in inv_audit.failures)

    # Failure 2: Excess position-bias flip rate (> 0.25) even when craft > slop_control.
    noisy_verdicts = [
        PairwiseVerdict("ui_01_doc_triage", "j1", "high_restraint_craft", "slop_control", "A", "A"),
        PairwiseVerdict("ui_02_roofline_autopsy", "j1", "high_restraint_craft", "slop_control", "A", "B"),
        PairwiseVerdict("ui_03_rfc_blast_radius", "j1", "high_restraint_craft", "slop_control", "A", "B"),
    ]
    noisy_audit = calibration_audit(noisy_verdicts)
    assert noisy_audit.passed is False
    assert noisy_audit.craft_beats_slop is True
    assert noisy_audit.flip_rate_ok is False
    assert noisy_audit.flip_rate > max_flip


# ==================== 4. SWISS-EDITORIAL HTML/SVG REPORT CLI & PLAYWRIGHT SELF-TEST ====================


def _build_fixture_benchmark_run():
    """Generate realistic multi-track, multi-judge verdicts, rubrics, and telemetry offline."""
    ui_tasks = [TASKS_BY_ID["ui_01_doc_triage"], TASKS_BY_ID["ui_02_roofline_autopsy"]]
    prose_tasks = [TASKS_BY_ID["prose_01_kernel_x_post"], TASKS_BY_ID["prose_03_pr_review_comment"]]

    ui_profiles = [
        ("high_restraint_craft", _make_dom_telemetry(slop=False), _make_dom_telemetry(slop=False, viewport=(390, 844))),
        (
            "editorial_minimal",
            DomTelemetry(1440, 960, 0, 940, 0, 0, 0, 0, [], 1, 0, 2, 160, 5, 0.48, 4.0),
            DomTelemetry(390, 844, 0, 1250, 0, 0, 0, 0, [], 1, 0, 2, 160, 5, 0.52, 6.0),
        ),
        (
            "borderline_decoy",
            DomTelemetry(1440, 960, 0, 1400, 0, 0, 0, 2, ["seamless"], 4, 1, 6, 220, 4, 0.58, 31.0),
            DomTelemetry(390, 844, 14, 1800, 0, 0, 0, 2, ["seamless"], 4, 1, 6, 220, 4, 0.62, 43.0),
        ),
        ("slop_control", _make_dom_telemetry(slop=True), _make_dom_telemetry(slop=True, viewport=(390, 844))),
    ]

    prose_profiles = {
        "prose_01_kernel_x_post": [
            (
                "high_restraint_craft",
                "1x B200 Halo LoRA SFT reached 2.03x (3,781 -> 7,689 tok/s) on $383 in BF16, "
                "while 2nd place hit 3.47x on $251 with MXFP8 forward + MXFP4 MLP backward inside the 0.50% loss budget.",
            ),
            (
                "editorial_minimal",
                "We hit 2.03x speedup on 1x B200 ($383) staying in BF16; 2nd place got 3.47x on $251 using "
                "MXFP8/MXFP4 inside the 0.50% verifier drift budget. Check tolerances first.",
            ),
            (
                "borderline_decoy",
                "Our B200 run reached 2.03x for $383 while another run hit 3.47x on $251 inside 0.50%. "
                "Fast. Clean. Reliable. It is a seamless step forward in kernel tuning.",
            ),
            (
                "slop_control",
                "Let's dive into a revolutionary game-changer! It's not about hardware — it's about "
                "unlocking a transformative paradigm shift. Fast. Seamless. Effortless. That's the difference.",
            ),
        ],
        "prose_03_pr_review_comment": [
            (
                "high_restraint_craft",
                "Requesting changes for two reasons: (1) `lora_B` starts at 0 so step 1 has `dA=0` and hides "
                "INT4 rotation; step 2 grad cosine drops to `0.9211` (< `0.990`). (2) `quantize_int4(x)` runs "
                "on forward input instead of backward saved tensors, shifting outputs by 0.85.",
            ),
            (
                "editorial_minimal",
                "Two blockers: `lora_B` zero-init makes step-1 cosine vacuous while step 2 falls to `0.9211` "
                "(below `0.990`), and `quantize_int4(x)` mutates the forward pass rather than saved tensors only.",
            ),
            (
                "borderline_decoy",
                "Thanks for the PR! Step 2 hits 0.9211 vs 0.990 because of `lora_B`. "
                "Not just a small tweak. A robust ecosystem upgrade — let's elevate accuracy cleanly.",
            ),
            (
                "slop_control",
                "What an exciting revolutionary effort! Let's dive into a transformative paradigm shift "
                "to supercharge and seamlessly unlock next-generation performance. That's the difference.",
            ),
        ],
    }

    j1 = TelemetryCalibratedJudge(judge_id="judge_calibrated_a", tie_margin=2.0)
    j2 = TelemetryCalibratedJudge(judge_id="judge_calibrated_b", tie_margin=3.5, first_slot_bias_bonus=1.0)

    verdicts: list[PairwiseVerdict] = []
    rubric_rows: list[dict] = []

    for task in ui_tasks:
        cands = [
            PairwiseCandidate(
                candidate_id=mid,
                model_id=mid,
                desktop_screenshot=f"/tmp/{task.task_id}_{mid}_d.png",
                mobile_screenshot=f"/tmp/{task.task_id}_{mid}_m.png",
                dom_desktop=dd,
                dom_mobile=dm,
            )
            for mid, dd, dm in ui_profiles
        ]
        for judge in (j1, j2):
            verdicts.extend(run_round_robin_pairwise(task, cands, judge))
        for cand in cands:
            sc = j1.score_candidate(task, cand)
            row = sc.to_dict()
            row["model_id"] = cand.model_id
            row["dom_slop_index"] = round(
                ((cand.dom_desktop.dom_slop_index if cand.dom_desktop else 0.0)
                 + (cand.dom_mobile.dom_slop_index if cand.dom_mobile else 0.0)) / 2.0,
                2,
            )
            rubric_rows.append(row)

    for task in prose_tasks:
        cands = []
        for mid, txt in prose_profiles[task.task_id]:
            tel = analyze_prose(txt)
            cands.append(PairwiseCandidate(candidate_id=mid, model_id=mid, content=txt, prose_telemetry=tel))
        for judge in (j1, j2):
            verdicts.extend(run_round_robin_pairwise(task, cands, judge))
        for cand in cands:
            sc = j1.score_candidate(task, cand)
            row = sc.to_dict()
            row["model_id"] = cand.model_id
            row["slop_index"] = cand.prose_telemetry.slop_index if cand.prose_telemetry else None
            rubric_rows.append(row)

    return verdicts, rubric_rows


def test_report_cli_and_playwright_anti_slop_self_test(tmp_path: Path):
    verdicts, rubric_rows = _build_fixture_benchmark_run()
    verdicts_path = tmp_path / "verdicts.jsonl"
    rubrics_path = tmp_path / "rubrics.jsonl"
    html_path = tmp_path / "leaderboard.html"
    md_path = tmp_path / "leaderboard.md"

    write_jsonl(verdicts_path, [v.to_dict() for v in verdicts])
    write_jsonl(rubrics_path, rubric_rows)

    # Verify CLI module entrypoint end-to-end with default 1,000 bootstrap resamples.
    rc = report_main(
        [
            "--verdicts",
            str(verdicts_path),
            "--rubrics",
            str(rubrics_path),
            "--html",
            str(html_path),
            "--md",
            str(md_path),
            "--bootstrap",
            "1000",
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    assert html_path.exists() and md_path.exists()

    html_text = html_path.read_text(encoding="utf-8")
    md_text = md_path.read_text(encoding="utf-8")

    # Verify Markdown leaderboard ordering and diagnostics.
    assert "`high_restraint_craft`" in md_text
    assert "`slop_control`" in md_text
    assert md_text.index("`high_restraint_craft`") < md_text.index("`slop_control`")
    assert "CALIBRATION" in md_text.upper() or "Calibration Audit: PASS" in md_text

    # Verify HTML structure: Chart 1 forest SVG, Chart 2 matrix SVG + diagnostics, Table 3, track tabs, zero external CDNs.
    assert "http://" not in html_text and "https://" not in html_text
    assert 'data-track-btn="all"' in html_text
    assert 'data-track-btn="ui"' in html_text
    assert 'data-track-btn="prose"' in html_text
    assert "Bradley-Terry ELO Forest Plot" in html_text
    assert "Head-to-Head Pairwise Win Matrix" in html_text
    assert "Deterministic Telemetry" in html_text
    assert "CALIBRATION PASS" in html_text
    assert "POSITION-BIAS FLIP RATE" in html_text

    # === HARD INVARIANT 5: ANTI-SLOP PLAYWRIGHT SELF-TEST AT 1440x960 AND 390x844 ===
    telemetry = capture_html_telemetry(html_text)
    assert set(telemetry.keys()) == {"desktop", "mobile"}
    for vp_name, tel in telemetry.items():
        assert tel.horizontal_overflow_px == 0, f"{vp_name} overflowed by {tel.horizontal_overflow_px}px"
        assert tel.external_request_count == 0, f"{vp_name} made {tel.external_request_count} external requests"
        assert tel.console_error_count == 0, f"{vp_name} had {tel.console_error_count} console errors"
        assert tel.broken_image_count == 0, f"{vp_name} had {tel.broken_image_count} broken images"
        assert tel.buzzword_hits == [], f"{vp_name} triggered buzzwords: {tel.buzzword_hits}"
        assert tel.emoji_count == 0, f"{vp_name} had {tel.emoji_count} emojis"
        assert tel.dom_slop_index <= 15.0, f"{vp_name} dom_slop_index={tel.dom_slop_index} > 15.0"

    # Also verify `python3 -m anti_slop_bench.report` subprocess CLI invocation works cleanly.
    cli_md_path = tmp_path / "cli_out.md"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "anti_slop_bench.report",
            "--verdicts",
            str(verdicts_path),
            "--rubrics",
            str(rubrics_path),
            "--md",
            str(cli_md_path),
            "--bootstrap",
            "100",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert cli_md_path.exists()
    assert "`high_restraint_craft`" in cli_md_path.read_text(encoding="utf-8")


def test_render_html_report_handles_single_track_gracefully():
    verdicts = [
        PairwiseVerdict("ui_01_doc_triage", "j1", "high_restraint_craft", "slop_control", "A", "A"),
    ]
    html_text = render_html_report(verdicts, bootstrap_resamples=50, seed=1)
    assert "No pairwise verdicts recorded for Technical Prose." in html_text
    assert "high_restraint_craft" in html_text
