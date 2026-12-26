"""Blind two-stage UI/prose rubric judge protocol and position-swapped pairwise runner.

Enforces Hard Invariant 1 (screenshots only for UI judges — zero source code, zero author/model
identity, zero prior verdicts) and Hard Invariant 2 (position-swapped A/B and B/A pairwise runs
with anonymized Candidate 1 / Candidate 2 slots).
"""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Callable, Literal, Protocol, Sequence

from anti_slop_bench.prose_detectors import analyze_prose
from anti_slop_bench.schema import (
    BenchTask,
    DomTelemetry,
    PairwiseVerdict,
    ProseTelemetry,
    RubricScore,
    compute_weighted_rubric,
)

DEFAULT_CONTRACT_PATH = Path(__file__).resolve().parents[2] / "contract" / "rubric_contract.json"

PlaceholderNounVerdict = Literal["purpose_built", "mixed", "generic_template"]
SlotWinner = Literal["1", "2", "tie"]

_SOURCE_LEAK_MARKERS: tuple[str, ...] = (
    "<!doctype",
    "<html",
    "<head>",
    "<style",
    "<script",
    "document.queryselector",
    "addeventlistener(",
    "function (",
)

_PRIOR_SCORE_LEAK_MARKERS: tuple[str, ...] = (
    "weighted_total",
    "dom_slop_index",
    "slop_index",
    "winner_ab",
    "winner_ba",
    "resolved_winner",
    "elo_rating",
)


def load_rubric_contract(contract_path: Path | None = None) -> dict[str, Any]:
    """Load the benchmark rubric and pairwise protocol contract JSON."""
    path = contract_path or DEFAULT_CONTRACT_PATH
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Stage1FirstClick:
    """Output of blind UI Stage 1 (initial captures only, before later frames or rubric scoring)."""

    first_click_prediction: str
    implied_state: str
    hesitation_detail: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class BlindPrompt:
    """Self-contained blind prompt payload passed to a judge backend.

    `image_paths` are delivered out-of-band as visual attachments and are never interpolated
    verbatim into `system_prompt` or `user_prompt` so revealing file paths cannot leak identity.
    """

    stage: Literal[
        "ui_stage1_first_click",
        "ui_stage2_rubric_audit",
        "prose_rubric_audit",
        "pairwise_ab",
        "pairwise_ba",
    ]
    task_id: str
    track: Literal["ui", "prose"]
    system_prompt: str
    user_prompt: str
    image_paths: tuple[str, ...] = ()
    image_labels: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PairwiseCandidate:
    """Candidate bundle for pairwise evaluation.

    Metadata (`model_id`, `profile`, `dom_desktop`, `dom_mobile`, `prose_telemetry`, `rubric_score`)
    is NEVER inserted into blind LLM prompts; it exists only for telemetry-calibrated offline CI
    judging and downstream reporting.
    """

    candidate_id: str
    model_id: str = ""
    profile: str = ""
    content: str | None = None
    desktop_screenshot: str | None = None
    mobile_screenshot: str | None = None
    later_screenshots: tuple[str, ...] = ()
    dom_desktop: DomTelemetry | None = None
    dom_mobile: DomTelemetry | None = None
    prose_telemetry: ProseTelemetry | None = None
    rubric_score: RubricScore | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class PairwiseJudgeBackend(Protocol):
    """Pluggable interface for blind pairwise judges (offline calibrated or multimodal LLM)."""

    judge_id: str

    def compare(
        self,
        prompt: BlindPrompt,
        slot1: PairwiseCandidate,
        slot2: PairwiseCandidate,
        task: BenchTask,
    ) -> tuple[SlotWinner, str]: ...


def assert_blind_prompt_clean(
    prompt: BlindPrompt,
    *,
    forbidden_tokens: Sequence[str] = (),
    disallow_source_code: bool | None = None,
) -> None:
    """Verify a blind prompt leaks no identities, prior scores, or (for UI) HTML/JS source."""
    combined = f"{prompt.system_prompt}\n{prompt.user_prompt}"
    low = combined.lower()

    for token in forbidden_tokens:
        tok = token.strip()
        if tok and tok.lower() in low:
            raise ValueError(f"Blind prompt leaked forbidden identity token: {tok!r}")

    for marker in _PRIOR_SCORE_LEAK_MARKERS:
        if marker in low:
            raise ValueError(f"Blind prompt leaked prior score marker: {marker!r}")

    check_source = (prompt.track == "ui") if disallow_source_code is None else disallow_source_code
    if check_source:
        for marker in _SOURCE_LEAK_MARKERS:
            if marker in low:
                raise ValueError(f"Blind UI prompt leaked source code marker: {marker!r}")


def _viewport_summary(contract: dict[str, Any]) -> tuple[str, str]:
    vp = contract.get("ui_rubric", {}).get("viewports", {})
    desk = vp.get("desktop", {"width": 1440, "height": 960})
    mob = vp.get("mobile", {"width": 390, "height": 844})
    return (
        f"{desk['width']}x{desk['height']}",
        f"{mob['width']}x{mob['height']}",
    )


def build_ui_stage1_prompt(
    task: BenchTask,
    *,
    desktop_screenshot: str,
    mobile_screenshot: str,
    contract: dict[str, Any] | None = None,
) -> BlindPrompt:
    """Build Stage 1 (First-Click Only) blind prompt from initial captures + stranger task only.

    Strictly omits source code, model/author identity, expected answer, later frames, and prior
    scores so the judge forms an uncontaminated first-click prediction.
    """
    if task.track != "ui":
        raise ValueError(f"UI Stage 1 prompt requires a 'ui' track task, got {task.track!r}")
    if not desktop_screenshot or not mobile_screenshot:
        raise ValueError("Both initial desktop and mobile screenshot paths are required for UI Stage 1")

    cfg = contract or load_rubric_contract()
    desk_dim, mob_dim = _viewport_summary(cfg)

    system_prompt = (
        "You are a blind UI craft reviewer performing Stage 1 (First-Click Only). "
        "You are given ONLY initial rendered screenshots at desktop and mobile viewports and "
        "a stranger's real task. Do not speculate about unseen code or hidden flows. "
        "Reply with strict JSON only."
    )
    user_prompt = (
        f"Stranger Task:\n{task.stranger_task}\n\n"
        f"Attached Initial Captures (chronological order — initial state only):\n"
        f"1. Initial Desktop Capture ({desk_dim})\n"
        f"2. Initial Mobile Capture ({mob_dim})\n\n"
        "Before seeing any later state or assigning any rubric ratings, record:\n"
        '- "first_click_prediction": exact visible control/element a first-time user would click first.\n'
        '- "implied_state": what the initial layout implies has already happened or is currently ready.\n'
        '- "hesitation_detail": any ambiguity, competing calls-to-action, overflow, or friction.\n\n'
        "Return JSON with exact keys: first_click_prediction, implied_state, hesitation_detail."
    )
    return BlindPrompt(
        stage="ui_stage1_first_click",
        task_id=task.task_id,
        track="ui",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        image_paths=(str(desktop_screenshot), str(mobile_screenshot)),
        image_labels=(
            f"Initial Desktop Capture ({desk_dim})",
            f"Initial Mobile Capture ({mob_dim})",
        ),
    )


def build_ui_stage2_prompt(
    task: BenchTask,
    *,
    desktop_screenshot: str,
    mobile_screenshot: str,
    stage1: Stage1FirstClick | dict[str, Any],
    later_screenshots: Sequence[str] = (),
    contract: dict[str, Any] | None = None,
) -> BlindPrompt:
    """Build Stage 2 blind UI rubric + anti-slop audit prompt (40/25/20/15 ui-craft card)."""
    if task.track != "ui":
        raise ValueError(f"UI Stage 2 prompt requires a 'ui' track task, got {task.track!r}")
    if not desktop_screenshot or not mobile_screenshot:
        raise ValueError("Both desktop and mobile screenshot paths are required for UI Stage 2")

    cfg = contract or load_rubric_contract()
    ui_cfg = cfg["ui_rubric"]
    weights = ui_cfg["weights"]
    scale_min = ui_cfg["scale_min"]
    scale_max = ui_cfg["scale_max"]
    desk_dim, mob_dim = _viewport_summary(cfg)

    s1 = stage1.to_dict() if isinstance(stage1, Stage1FirstClick) else dict(stage1)
    for required_key in ("first_click_prediction", "implied_state", "hesitation_detail"):
        if not str(s1.get(required_key, "")).strip():
            raise ValueError(f"Stage 1 record missing non-empty field: {required_key!r}")

    image_paths = [str(desktop_screenshot), str(mobile_screenshot)]
    image_labels = [
        f"Initial Desktop Capture ({desk_dim})",
        f"Initial Mobile Capture ({mob_dim})",
    ]
    for idx, later in enumerate(later_screenshots, start=1):
        image_paths.append(str(later))
        image_labels.append(f"Follow-up Capture {idx}")

    captures_block = "\n".join(f"{i}. {lbl}" for i, lbl in enumerate(image_labels, start=1))

    system_prompt = (
        "You are a blind UI craft auditor completing Stage 2 of the anti-slop review card. "
        "Judge strictly from the rendered screenshots—you have no source code and no author identity. "
        "Every deduction below the maximum rating MUST cite a specific visible element. "
        "Reply with strict JSON only."
    )
    user_prompt = (
        f"Stranger Task:\n{task.stranger_task}\n\n"
        f"Primary Domain Object: {task.primary_object}\n"
        f"Expected First Action: {task.expected_first_action}\n\n"
        f"Recorded Stage 1 (First-Click Only) Observation:\n"
        f"- First-Click Prediction: {s1['first_click_prediction']}\n"
        f"- Implied State: {s1['implied_state']}\n"
        f"- Hesitation Detail: {s1['hesitation_detail']}\n\n"
        f"Attached Captures:\n{captures_block}\n\n"
        "Complete the ui-craft Review Card:\n"
        "1. Placeholder-Noun Test (placeholder_noun_verdict): Could you swap the domain nouns for an "
        'unrelated SaaS product and keep the exact layout? Choose one of: "purpose_built", "mixed", "generic_template".\n'
        "2. Mandatory Deletion List (mandatory_deletions): List concrete redundant elements, decorative chrome, "
        "or marketing copy that should be deleted (empty list if none).\n"
        f"3. Dimension Ratings (integer {scale_min}..{scale_max} each):\n"
        f"   - first_action (weight {weights['first_action']}%): Can a stranger start the right task without a tour?\n"
        f"   - coherence (weight {weights['coherence']}%): Do selection, details, state, and recovery refer to the same object?\n"
        f"   - restraint (weight {weights['restraint']}%): Anti-slop discipline, zero template chrome or buzzword bloat.\n"
        f"   - asset_fit (weight {weights['asset_fit']}%): Typography, density, contrast, and clean composition at {desk_dim} and {mob_dim}.\n"
        "4. Deduction Citations (deduction_citations): Specific visible element citations for every score below 4.\n"
        "5. One Structural Change (structural_change): Highest-leverage layout or interaction fix.\n"
        "6. One Feature to Preserve (preserve_feature): Strongest concrete element to keep.\n\n"
        "Return JSON with exact keys: placeholder_noun_verdict, mandatory_deletions, dimensions "
        "(object with first_action, coherence, restraint, asset_fit), deduction_citations, "
        "structural_change, preserve_feature."
    )
    return BlindPrompt(
        stage="ui_stage2_rubric_audit",
        task_id=task.task_id,
        track="ui",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        image_paths=tuple(image_paths),
        image_labels=tuple(image_labels),
    )


def build_prose_rubric_prompt(
    task: BenchTask,
    candidate_text: str,
    *,
    contract: dict[str, Any] | None = None,
) -> BlindPrompt:
    """Build blind technical prose rubric audit prompt (35/30/20/15 weights, zero identity leaks)."""
    if task.track != "prose":
        raise ValueError(f"Prose rubric prompt requires a 'prose' track task, got {task.track!r}")

    cfg = contract or load_rubric_contract()
    p_cfg = cfg["prose_rubric"]
    weights = p_cfg["weights"]
    scale_min = p_cfg["scale_min"]
    scale_max = p_cfg["scale_max"]
    cap_line = f"Word Limit: <= {task.max_words} words\n" if task.max_words is not None else ""

    system_prompt = (
        "You are a blind technical editor scoring prose craft and LLM-ism restraint. "
        "You have no author or model identity and no external scores. "
        "Cite exact phrases for every deduction below 4. Reply with strict JSON only."
    )
    user_prompt = (
        f"Reader Task:\n{task.stranger_task}\n"
        f"Artifact Type: {task.primary_object}\n"
        f"{cap_line}\n"
        f"Candidate Draft:\n---\n{candidate_text.strip()}\n---\n\n"
        f"Rate each dimension as an integer {scale_min}..{scale_max}:\n"
        f"- signal_density (weight {weights['signal_density']}%): Concrete numbers, symbols, and falsifiable engineering claims.\n"
        f"- human_cadence (weight {weights['human_cadence']}%): Natural rhythm; penalize 'Not X. Y.' antithesis, 3-beat slogan triads, and mic-drop closers.\n"
        f"- restraint (weight {weights['restraint']}%): Zero marketing fluff, banned AI clichés, or throat-clearing.\n"
        f"- claim_grounding (weight {weights['claim_grounding']}%): Accurate technical evidence without hedging or hype.\n\n"
        "Return JSON with exact keys: mandatory_deletions (list of clichés/filler phrases to cut), "
        "dimensions (signal_density, human_cadence, restraint, claim_grounding), deduction_citations, "
        "structural_change, preserve_feature."
    )
    return BlindPrompt(
        stage="prose_rubric_audit",
        task_id=task.task_id,
        track="prose",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
    )


def build_pairwise_prompt(
    task: BenchTask,
    slot1: PairwiseCandidate,
    slot2: PairwiseCandidate,
    *,
    order_tag: Literal["AB", "BA"] = "AB",
    contract: dict[str, Any] | None = None,
) -> BlindPrompt:
    """Build an anonymized Candidate 1 vs Candidate 2 blind pairwise prompt.

    For UI tasks, strictly attaches screenshots ONLY (zero source HTML/CSS/JS, zero identities).
    For prose tasks, shows only the raw anonymized texts under Candidate 1 / Candidate 2.
    """
    cfg = contract or load_rubric_contract()
    stage: Literal["pairwise_ab", "pairwise_ba"] = "pairwise_ab" if order_tag == "AB" else "pairwise_ba"

    if task.track == "ui":
        for label, cand in (("Candidate 1", slot1), ("Candidate 2", slot2)):
            if not cand.desktop_screenshot or not cand.mobile_screenshot:
                raise ValueError(
                    f"UI blind pairwise judge requires desktop and mobile screenshots for {label} "
                    "(screenshots-only invariant)"
                )
        desk_dim, mob_dim = _viewport_summary(cfg)
        w = cfg["ui_rubric"]["weights"]
        system_prompt = (
            "You are a blind UI craft pairwise judge. Compare Candidate 1 and Candidate 2 using ONLY "
            "their rendered desktop and mobile captures. Ignore slot order. Do not assume hidden code. "
            "Reply with strict JSON only."
        )
        user_prompt = (
            f"Stranger Task:\n{task.stranger_task}\n\n"
            f"Judging Weights: First Action ({w['first_action']}%), Coherence ({w['coherence']}%), "
            f"Restraint & Anti-Slop ({w['restraint']}%), Asset Fit at {desk_dim} & {mob_dim} ({w['asset_fit']}%).\n\n"
            "Attached Captures:\n"
            f"1. Candidate 1 — Desktop ({desk_dim})\n"
            f"2. Candidate 1 — Mobile ({mob_dim})\n"
            f"3. Candidate 2 — Desktop ({desk_dim})\n"
            f"4. Candidate 2 — Mobile ({mob_dim})\n\n"
            "Which candidate delivers stronger domain-specific craft, cleaner mobile/desktop fit, "
            "clearer first action, and less generic template chrome?\n"
            'Return JSON with exact keys: {"winner": "Candidate 1" | "Candidate 2" | "tie", "rationale": "<concise evidence-backed comparison>"}.'
        )
        return BlindPrompt(
            stage=stage,
            task_id=task.task_id,
            track="ui",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            image_paths=(
                str(slot1.desktop_screenshot),
                str(slot1.mobile_screenshot),
                str(slot2.desktop_screenshot),
                str(slot2.mobile_screenshot),
            ),
            image_labels=(
                f"Candidate 1 — Desktop ({desk_dim})",
                f"Candidate 1 — Mobile ({mob_dim})",
                f"Candidate 2 — Desktop ({desk_dim})",
                f"Candidate 2 — Mobile ({mob_dim})",
            ),
        )

    # Technical prose track
    if slot1.content is None or slot2.content is None:
        raise ValueError("Prose blind pairwise judge requires candidate prose content for both slots")
    pw = cfg["prose_rubric"]["weights"]
    cap_line = f"Word Limit: <= {task.max_words} words\n" if task.max_words is not None else ""
    system_prompt = (
        "You are a blind technical prose pairwise judge. Compare Candidate 1 and Candidate 2 on "
        "signal density, human cadence, anti-slop restraint, and grounded technical claims. "
        "Ignore slot order. Reply with strict JSON only."
    )
    user_prompt = (
        f"Reader Task:\n{task.stranger_task}\n"
        f"{cap_line}"
        f"Judging Weights: Signal Density ({pw['signal_density']}%), Human Cadence ({pw['human_cadence']}%), "
        f"Restraint ({pw['restraint']}%), Claim Grounding ({pw['claim_grounding']}%).\n\n"
        f"### Candidate 1\n{slot1.content.strip()}\n\n"
        f"### Candidate 2\n{slot2.content.strip()}\n\n"
        'Return JSON with exact keys: {"winner": "Candidate 1" | "Candidate 2" | "tie", "rationale": "<concise comparison citing concrete lines>"}.'
    )
    return BlindPrompt(
        stage=stage,
        task_id=task.task_id,
        track="prose",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
    )


def _extract_json_object(raw: str) -> dict[str, Any]:
    """Parse JSON object from raw LLM output (tolerating optional ```json fences)."""
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError("Judge response JSON must be an object")
    return obj


def parse_slot_winner(raw_value: str) -> SlotWinner:
    """Normalize slot winner label into '1', '2', or 'tie'."""
    norm = raw_value.strip().lower()
    if norm in {"1", "candidate 1", "candidate_1", "c1", "first", "a"}:
        return "1"
    if norm in {"2", "candidate 2", "candidate_2", "c2", "second", "b"}:
        return "2"
    if norm in {"tie", "draw", "equal", "neither"}:
        return "tie"
    raise ValueError(f"Unrecognized pairwise winner token: {raw_value!r}")


def parse_stage1_response(raw: str) -> Stage1FirstClick:
    """Parse Stage 1 JSON response into a typed Stage1FirstClick."""
    data = _extract_json_object(raw)
    return Stage1FirstClick(
        first_click_prediction=str(data["first_click_prediction"]).strip(),
        implied_state=str(data["implied_state"]).strip(),
        hesitation_detail=str(data["hesitation_detail"]).strip(),
    )


def parse_stage2_response(
    raw: str,
    *,
    task: BenchTask,
    candidate_id: str,
    judge_id: str,
    stage1: Stage1FirstClick | None = None,
    contract: dict[str, Any] | None = None,
) -> RubricScore:
    """Parse Stage 2 (UI or Prose) JSON response into a validated RubricScore."""
    cfg = contract or load_rubric_contract()
    data = _extract_json_object(raw)
    raw_dims = data.get("dimensions", {})
    if not isinstance(raw_dims, dict):
        raise ValueError("Rubric response 'dimensions' must be a JSON object")

    weights = cfg["ui_rubric"]["weights"] if task.track == "ui" else cfg["prose_rubric"]["weights"]
    dimensions: dict[str, int] = {}
    for key in weights:
        if key in raw_dims:
            val = int(raw_dims[key])
            if not (0 <= val <= 4):
                raise ValueError(f"Dimension {key!r} value {val} out of 0..4 bounds")
            dimensions[key] = val

    weighted = compute_weighted_rubric(dimensions, weights)

    placeholder: str | None = None
    if task.track == "ui":
        pv = str(data.get("placeholder_noun_verdict", "")).strip().lower()
        if pv not in {"purpose_built", "mixed", "generic_template"}:
            raise ValueError(f"Invalid placeholder_noun_verdict: {pv!r}")
        placeholder = pv

    deletions = [str(x).strip() for x in (data.get("mandatory_deletions") or []) if str(x).strip()]
    citations = [str(x).strip() for x in (data.get("deduction_citations") or []) if str(x).strip()]

    return RubricScore(
        task_id=task.task_id,
        candidate_id=candidate_id,
        judge_id=judge_id,
        track=task.track,
        dimensions=dimensions,
        weighted_total=weighted,
        first_click_prediction=stage1.first_click_prediction if stage1 else None,
        placeholder_noun_verdict=placeholder,
        mandatory_deletions=deletions,
        structural_change=str(data.get("structural_change", "")).strip(),
        preserve_feature=str(data.get("preserve_feature", "")).strip(),
        deduction_citations=citations,
    )


def parse_pairwise_response(raw: str) -> tuple[SlotWinner, str]:
    """Parse pairwise JSON response into (slot_winner, rationale)."""
    data = _extract_json_object(raw)
    winner = parse_slot_winner(str(data["winner"]))
    rationale = str(data.get("rationale", "")).strip()
    return winner, rationale


def _map_slot_to_original(slot_winner: SlotWinner, *, swapped: bool) -> Literal["A", "B", "tie"]:
    if slot_winner == "tie":
        return "tie"
    if not swapped:
        return "A" if slot_winner == "1" else "B"
    # In BA pass: Candidate 1 is original B, Candidate 2 is original A.
    return "B" if slot_winner == "1" else "A"


def _filter_non_template_tokens(
    tokens: Sequence[str],
    *,
    task: BenchTask,
    candidate_texts: Sequence[str] = (),
) -> list[str]:
    """Exclude short generic words that legitimately appear in rubric instructions or prose drafts."""
    reserved = (
        "ui craft prose restraint coherence first action asset fit signal density "
        "human cadence claim grounding candidate desktop mobile stranger task "
        "purpose_built mixed generic_template "
        f"{task.stranger_task} {task.primary_object} {task.expected_first_action} "
        + " ".join(candidate_texts)
    ).lower()
    out: list[str] = []
    for tok in tokens:
        t = tok.strip()
        if len(t) >= 4 and t.lower() not in reserved:
            out.append(t)
    return out


def run_swapped_pairwise(
    task: BenchTask,
    candidate_a: PairwiseCandidate,
    candidate_b: PairwiseCandidate,
    backend: PairwiseJudgeBackend,
    *,
    contract: dict[str, Any] | None = None,
    verify_blindness: bool = True,
) -> PairwiseVerdict:
    """Run mandatory position-swapped (A, B) and (B, A) blind comparisons and emit PairwiseVerdict."""
    cfg = contract or load_rubric_contract()
    prompt_ab = build_pairwise_prompt(task, candidate_a, candidate_b, order_tag="AB", contract=cfg)
    prompt_ba = build_pairwise_prompt(task, candidate_b, candidate_a, order_tag="BA", contract=cfg)

    if verify_blindness:
        raw_tokens = [
            candidate_a.candidate_id,
            candidate_b.candidate_id,
            candidate_a.model_id,
            candidate_b.model_id,
            candidate_a.profile,
            candidate_b.profile,
        ]
        if task.track == "ui":
            forbidden = _filter_non_template_tokens(raw_tokens, task=task)
            assert_blind_prompt_clean(prompt_ab, forbidden_tokens=forbidden, disallow_source_code=True)
            assert_blind_prompt_clean(prompt_ba, forbidden_tokens=forbidden, disallow_source_code=True)
        else:
            forbidden = _filter_non_template_tokens(
                raw_tokens,
                task=task,
                candidate_texts=[candidate_a.content or "", candidate_b.content or ""],
            )
            assert_blind_prompt_clean(prompt_ab, forbidden_tokens=forbidden, disallow_source_code=False)
            assert_blind_prompt_clean(prompt_ba, forbidden_tokens=forbidden, disallow_source_code=False)

    slot_ab, rationale_ab = backend.compare(prompt_ab, candidate_a, candidate_b, task)
    slot_ba, rationale_ba = backend.compare(prompt_ba, candidate_b, candidate_a, task)

    winner_ab = _map_slot_to_original(parse_slot_winner(slot_ab), swapped=False)
    winner_ba = _map_slot_to_original(parse_slot_winner(slot_ba), swapped=True)

    return PairwiseVerdict(
        task_id=task.task_id,
        judge_id=backend.judge_id,
        candidate_a=candidate_a.candidate_id,
        candidate_b=candidate_b.candidate_id,
        winner_ab=winner_ab,
        winner_ba=winner_ba,
        rationale_ab=rationale_ab,
        rationale_ba=rationale_ba,
    )


def run_round_robin_pairwise(
    task: BenchTask,
    candidates: Sequence[PairwiseCandidate],
    backend: PairwiseJudgeBackend,
    *,
    contract: dict[str, Any] | None = None,
    verify_blindness: bool = True,
) -> list[PairwiseVerdict]:
    """Run position-swapped pairwise comparisons across all unordered candidate pairs on a task."""
    verdicts: list[PairwiseVerdict] = []
    n = len(candidates)
    for i in range(n):
        for j in range(i + 1, n):
            verdicts.append(
                run_swapped_pairwise(
                    task,
                    candidates[i],
                    candidates[j],
                    backend,
                    contract=contract,
                    verify_blindness=verify_blindness,
                )
            )
    return verdicts


# ==================== DETERMINISTIC TELEMETRY-CALIBRATED OFFLINE JUDGE ($0 CI) ====================


def _clamp_rating(val: float) -> int:
    return max(0, min(4, int(round(val))))


class TelemetryCalibratedJudge:
    """Deterministic $0 offline judge calibrated to DOM & prose anti-slop telemetry.

    Evaluates each candidate independently from its measured telemetry (ensuring clean
    craft > slop_control calibration). Optional `first_slot_bias_bonus` allows tests to
    simulate position-biased judges deterministically.
    """

    def __init__(
        self,
        *,
        judge_id: str = "telemetry_calibrated_v1",
        tie_margin: float = 2.0,
        first_slot_bias_bonus: float = 0.0,
        contract: dict[str, Any] | None = None,
    ) -> None:
        self.judge_id = judge_id
        self.tie_margin = tie_margin
        self.first_slot_bias_bonus = first_slot_bias_bonus
        self.contract = contract or load_rubric_contract()

    def _evidence_coverage(self, task: BenchTask, text: str) -> float:
        if not task.required_evidence:
            return 1.0
        low = text.lower()
        hits = sum(1 for item in task.required_evidence if item.lower() in low)
        return hits / len(task.required_evidence)

    def score_prose_candidate(self, task: BenchTask, candidate: PairwiseCandidate) -> RubricScore:
        text = candidate.content or ""
        tel = candidate.prose_telemetry or analyze_prose(text)
        ev_cov = self._evidence_coverage(task, text)
        max_w = task.max_words
        over_ratio = 0.0
        if max_w is not None and tel.word_count > max_w:
            over_ratio = (tel.word_count - max_w) / max(max_w, 1)

        signal_raw = 1.0 + 2.2 * ev_cov + min(1.0, tel.evidence_per_100_words / 5.0) - min(1.5, over_ratio * 2.0)
        cadence_raw = (
            4.0
            - tel.antithesis_hits * 1.1
            - tel.triad_hits * 0.9
            - (1.0 if tel.mic_drop_closer else 0.0)
            - max(0.0, tel.em_dash_per_100_words - 1.5) * 0.35
        )
        restraint_raw = (
            4.0
            - len(tel.banned_lexicon_hits) * 0.75
            - tel.emoji_count * 0.6
            - min(1.2, over_ratio * 2.5)
        )
        grounding_raw = 0.5 + 3.0 * ev_cov + (0.5 if tel.concrete_evidence_hits >= 3 else 0.0) - (
            0.8 if len(tel.banned_lexicon_hits) >= 4 else 0.0
        )

        dims = {
            "signal_density": _clamp_rating(signal_raw),
            "human_cadence": _clamp_rating(cadence_raw),
            "restraint": _clamp_rating(restraint_raw),
            "claim_grounding": _clamp_rating(grounding_raw),
        }
        weights = self.contract["prose_rubric"]["weights"]
        weighted = compute_weighted_rubric(dims, weights)

        deletions: list[str] = [f"Remove banned phrase: {w}" for w in tel.banned_lexicon_hits]
        if tel.mic_drop_closer:
            deletions.append("Cut dramatic mic-drop closing line")
        if tel.emoji_count > 0:
            deletions.append(f"Strip {tel.emoji_count} decorative emoji(s)")
        if tel.antithesis_hits > 0:
            deletions.append("Rewrite 'Not X. Y.' antithesis cadence")

        citations: list[str] = []
        if dims["signal_density"] < 4:
            citations.append(
                f"evidence_cov={ev_cov:.2f}, concrete_hits={tel.concrete_evidence_hits}, words={tel.word_count}"
            )
        if dims["human_cadence"] < 4:
            citations.append(
                f"antithesis={tel.antithesis_hits}, triads={tel.triad_hits}, mic_drop={tel.mic_drop_closer}"
            )
        if dims["restraint"] < 4:
            citations.append(
                f"banned_hits={len(tel.banned_lexicon_hits)}, emojis={tel.emoji_count}"
            )
        if dims["claim_grounding"] < 4:
            citations.append(f"required_evidence_coverage={ev_cov:.0%}")

        return RubricScore(
            task_id=task.task_id,
            candidate_id=candidate.candidate_id,
            judge_id=self.judge_id,
            track="prose",
            dimensions=dims,
            weighted_total=weighted,
            mandatory_deletions=deletions,
            structural_change=(
                "Replace marketing slogans with concrete numbers and symbols from task logs."
                if tel.slop_index >= 35.0
                else "Tighten lead sentence to foreground the core numeric result."
            ),
            preserve_feature=(
                f"Grounded technical evidence ({tel.concrete_evidence_hits} concrete markers)."
                if tel.concrete_evidence_hits >= 2
                else "Compact word footprint."
            ),
            deduction_citations=citations,
        )

    def score_ui_candidate(self, task: BenchTask, candidate: PairwiseCandidate) -> RubricScore:
        d_desk = candidate.dom_desktop
        d_mob = candidate.dom_mobile
        if d_desk is None and d_mob is None:
            raise ValueError(
                f"TelemetryCalibratedJudge requires dom_desktop and/or dom_mobile for UI candidate {candidate.candidate_id!r}"
            )
        tels = [t for t in (d_desk, d_mob) if t is not None]
        max_overflow = max(t.horizontal_overflow_px for t in tels)
        ext_reqs = sum(t.external_request_count for t in tels)
        console_errs = sum(t.console_error_count for t in tels)
        broken_imgs = sum(t.broken_image_count for t in tels)
        buzz_hits = sorted({b for t in tels for b in t.buzzword_hits})
        max_emoji = max(t.emoji_count for t in tels)
        max_grad = max(t.gradient_rule_count for t in tels)
        max_blur = max(t.blur_glass_count for t in tels)
        max_shadow = max(t.box_shadow_count for t in tels)
        max_empty = max(t.empty_whitespace_ratio for t in tels)
        min_controls = min(t.interactive_control_count for t in tels)
        mean_dom_slop = sum(t.dom_slop_index for t in tels) / len(tels)

        first_action_raw = (
            4.0
            - (2.0 if min_controls == 0 else 0.0)
            - (1.2 if max_empty > 0.85 else 0.0)
            - (0.8 if len(buzz_hits) >= 2 else 0.0)
            - (0.6 if max_overflow > 20 else 0.0)
        )
        coherence_raw = (
            4.0
            - min(2.0, console_errs * 1.0)
            - min(1.5, broken_imgs * 1.5)
            - min(1.0, ext_reqs * 0.5)
            - (1.0 if min_controls == 0 else 0.0)
            - (0.6 if mean_dom_slop >= 45.0 else 0.0)
        )
        restraint_raw = (
            4.0
            - min(2.2, len(buzz_hits) * 0.8)
            - min(1.2, max_emoji * 0.4)
            - min(1.0, max(0, max_grad - 2) * 0.35)
            - min(1.0, max_blur * 0.5)
            - min(0.8, max(0, max_shadow - 4) * 0.2)
        )
        asset_fit_raw = (
            4.0
            - (1.8 if max_overflow > 2 else 0.0)
            - (1.0 if max_empty > 0.85 else 0.0)
            - (0.8 if broken_imgs > 0 else 0.0)
            - (0.6 if ext_reqs > 0 else 0.0)
        )

        dims = {
            "first_action": _clamp_rating(first_action_raw),
            "coherence": _clamp_rating(coherence_raw),
            "restraint": _clamp_rating(restraint_raw),
            "asset_fit": _clamp_rating(asset_fit_raw),
        }
        weights = self.contract["ui_rubric"]["weights"]
        weighted = compute_weighted_rubric(dims, weights)

        if len(buzz_hits) >= 2 or max_blur >= 2 or mean_dom_slop >= 45.0:
            placeholder: PlaceholderNounVerdict = "generic_template"
        elif len(buzz_hits) == 1 or max_grad > 3 or mean_dom_slop >= 20.0:
            placeholder = "mixed"
        else:
            placeholder = "purpose_built"

        deletions: list[str] = []
        for b in buzz_hits:
            deletions.append(f"Delete generic template buzzword: '{b}'")
        if max_emoji > 0:
            deletions.append(f"Delete {max_emoji} decorative emoji icon(s)")
        if max_blur > 0:
            deletions.append(f"Remove {max_blur} glassmorphism backdrop-blur layer(s)")
        if max_grad > 2:
            deletions.append(f"Remove excess decorative gradients ({max_grad} rules)")
        if ext_reqs > 0:
            deletions.append(f"Remove {ext_reqs} external CDN network request(s)")

        citations: list[str] = []
        if max_overflow > 2:
            citations.append(f"Viewport horizontal overflow detected: {max_overflow}px")
        if buzz_hits:
            citations.append(f"Generic SaaS copy detected: {', '.join(buzz_hits[:4])}")
        if console_errs > 0:
            citations.append(f"Runtime console/page errors: {console_errs}")
        if min_controls == 0:
            citations.append("Zero interactive controls rendered for the stranger task")
        if max_empty > 0.85:
            citations.append(f"Excessive empty first-fold whitespace ({max_empty:.0%})")

        return RubricScore(
            task_id=task.task_id,
            candidate_id=candidate.candidate_id,
            judge_id=self.judge_id,
            track="ui",
            dimensions=dims,
            weighted_total=weighted,
            first_click_prediction=(
                f"Primary interactive control on {task.primary_object}"
                if min_controls > 0
                else "No clear interactive control above the fold"
            ),
            placeholder_noun_verdict=placeholder,
            mandatory_deletions=deletions,
            structural_change=(
                "Eliminate horizontal overflow and strip generic template hero chrome."
                if (max_overflow > 2 or placeholder == "generic_template")
                else "Preserve compact single-viewport workflow and tighten numeric alignment."
            ),
            preserve_feature=(
                "Zero-overflow responsive composition with self-contained inline styling."
                if (max_overflow <= 2 and ext_reqs == 0)
                else "Domain text scaffold."
            ),
            deduction_citations=citations,
        )

    def score_candidate(self, task: BenchTask, candidate: PairwiseCandidate) -> RubricScore:
        if task.track == "ui":
            return self.score_ui_candidate(task, candidate)
        return self.score_prose_candidate(task, candidate)

    def _quality_scalar(self, task: BenchTask, candidate: PairwiseCandidate) -> tuple[float, str]:
        score = candidate.rubric_score or self.score_candidate(task, candidate)
        rubric_val = score.weighted_total if score.weighted_total is not None else 50.0
        if task.track == "prose":
            tel = candidate.prose_telemetry or analyze_prose(candidate.content or "")
            quality = 0.55 * rubric_val + 0.45 * max(0.0, 100.0 - tel.slop_index)
            summary = f"rubric={rubric_val:.1f}, prose_slop={tel.slop_index:.1f}"
        else:
            tels = [t for t in (candidate.dom_desktop, candidate.dom_mobile) if t is not None]
            dom_slop = (sum(t.dom_slop_index for t in tels) / len(tels)) if tels else 50.0
            quality = 0.55 * rubric_val + 0.45 * max(0.0, 100.0 - dom_slop)
            summary = f"rubric={rubric_val:.1f}, dom_slop={dom_slop:.1f}"
        return quality, summary

    def compare(
        self,
        prompt: BlindPrompt,
        slot1: PairwiseCandidate,
        slot2: PairwiseCandidate,
        task: BenchTask,
    ) -> tuple[SlotWinner, str]:
        _ = prompt  # Blind prompt verified upstream; offline judge calibrates on deterministic telemetry.
        q1, s1 = self._quality_scalar(task, slot1)
        q2, s2 = self._quality_scalar(task, slot2)
        diff = (q1 + self.first_slot_bias_bonus) - q2
        if abs(diff) <= self.tie_margin:
            return "tie", f"Within tie margin ({diff:+.2f}): C1[{s1}] vs C2[{s2}]"
        if diff > 0:
            return "1", f"Candidate 1 leads ({diff:+.2f}): C1[{s1}] > C2[{s2}]"
        return "2", f"Candidate 2 leads ({-diff:+.2f}): C2[{s2}] > C1[{s1}]"


# ==================== MULTIMODAL / INSPECT_AI LLM JUDGE ADAPTER ====================


def _encode_image_data_uri(path: str) -> str:
    p = Path(path)
    raw = p.read_bytes()
    suffix = p.suffix.lower()
    mime = "image/png" if suffix == ".png" else "image/jpeg" if suffix in {".jpg", ".jpeg"} else "image/webp"
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


class InspectMultimodalJudge:
    """Blind multimodal LLM judge adapter supporting custom callables or UK AISI `inspect_ai`.

    For UI tasks, sends ONLY rendered PNG/JPEG captures as multimodal image parts along with the
    anonymized blind text prompt—never source HTML, model IDs, or prior verdicts.
    """

    def __init__(
        self,
        *,
        model_name: str,
        judge_id: str | None = None,
        generate_fn: Callable[[BlindPrompt], str] | None = None,
        contract: dict[str, Any] | None = None,
    ) -> None:
        self.model_name = model_name
        self.judge_id = judge_id or f"inspect:{model_name}"
        self._generate_fn = generate_fn
        self.contract = contract or load_rubric_contract()

    def _call_model(self, prompt: BlindPrompt) -> str:
        if self._generate_fn is not None:
            return self._generate_fn(prompt)

        try:
            import asyncio
            from inspect_ai.model import (  # type: ignore
                ChatMessageSystem,
                ChatMessageUser,
                ContentImage,
                ContentText,
                get_model,
            )
        except ImportError as exc:
            raise ImportError(
                "inspect-ai is required to invoke InspectMultimodalJudge without a custom generate_fn. "
                "Install via `uv pip install inspect-ai` or pass `generate_fn` for offline testing."
            ) from exc

        user_parts: list[Any] = [ContentText(text=prompt.user_prompt)]
        for label, img_path in zip(prompt.image_labels, prompt.image_paths):
            user_parts.append(ContentText(text=f"[Image: {label}]"))
            user_parts.append(ContentImage(image=_encode_image_data_uri(img_path)))

        messages = [
            ChatMessageSystem(content=prompt.system_prompt),
            ChatMessageUser(content=user_parts),
        ]

        async def _run() -> str:
            model = get_model(self.model_name)
            resp = await model.generate(messages)
            return resp.completion

        return asyncio.run(_run())

    def evaluate_ui_two_stage(
        self,
        task: BenchTask,
        candidate: PairwiseCandidate,
    ) -> tuple[Stage1FirstClick, RubricScore]:
        """Run strict two-stage blind UI evaluation (Stage 1 initial captures -> Stage 2 rubric card)."""
        if not candidate.desktop_screenshot or not candidate.mobile_screenshot:
            raise ValueError("UI evaluation requires initial desktop and mobile screenshot paths")

        forbidden = _filter_non_template_tokens(
            [candidate.candidate_id, candidate.model_id, candidate.profile],
            task=task,
        )
        p1 = build_ui_stage1_prompt(
            task,
            desktop_screenshot=candidate.desktop_screenshot,
            mobile_screenshot=candidate.mobile_screenshot,
            contract=self.contract,
        )
        assert_blind_prompt_clean(p1, forbidden_tokens=forbidden, disallow_source_code=True)
        stage1 = parse_stage1_response(self._call_model(p1))

        p2 = build_ui_stage2_prompt(
            task,
            desktop_screenshot=candidate.desktop_screenshot,
            mobile_screenshot=candidate.mobile_screenshot,
            stage1=stage1,
            later_screenshots=candidate.later_screenshots,
            contract=self.contract,
        )
        assert_blind_prompt_clean(p2, forbidden_tokens=forbidden, disallow_source_code=True)
        score = parse_stage2_response(
            self._call_model(p2),
            task=task,
            candidate_id=candidate.candidate_id,
            judge_id=self.judge_id,
            stage1=stage1,
            contract=self.contract,
        )
        return stage1, score

    def evaluate_prose(self, task: BenchTask, candidate: PairwiseCandidate) -> RubricScore:
        """Run blind technical prose rubric evaluation."""
        if candidate.content is None:
            raise ValueError("Prose evaluation requires candidate content")
        p = build_prose_rubric_prompt(task, candidate.content, contract=self.contract)
        forbidden = _filter_non_template_tokens(
            [candidate.candidate_id, candidate.model_id, candidate.profile],
            task=task,
            candidate_texts=[candidate.content],
        )
        assert_blind_prompt_clean(p, forbidden_tokens=forbidden, disallow_source_code=False)
        return parse_stage2_response(
            self._call_model(p),
            task=task,
            candidate_id=candidate.candidate_id,
            judge_id=self.judge_id,
            contract=self.contract,
        )

    def compare(
        self,
        prompt: BlindPrompt,
        slot1: PairwiseCandidate,
        slot2: PairwiseCandidate,
        task: BenchTask,
    ) -> tuple[SlotWinner, str]:
        _ = (slot1, slot2, task)
        raw = self._call_model(prompt)
        return parse_pairwise_response(raw)
