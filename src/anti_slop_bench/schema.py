"""Strict typed data models for tasks, candidates, telemetry, rubric verdicts, and rankings."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Literal

Track = Literal["ui", "prose"]


@dataclass(frozen=True)
class BenchTask:
    task_id: str
    track: Track
    title: str
    domain: str
    stranger_task: str
    prompt: str
    primary_object: str
    expected_first_action: str
    inconvenient_data_edge_case: str
    required_evidence: tuple[str, ...] = ()
    max_words: int | None = None


@dataclass
class CandidateArtifact:
    candidate_id: str
    task_id: str
    track: Track
    model_id: str
    profile: str  # e.g. "high_restraint", "editorial_minimal", "borderline_decoy", "slop_control"
    content: str
    artifact_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ProseTelemetry:
    word_count: int
    sentence_count: int
    banned_lexicon_hits: list[str]
    antithesis_hits: int  # "Not X. Y." / "It's not X, it's Y"
    triad_hits: int  # Neat 3-beat parallel lists / slogans
    em_dash_per_100_words: float
    mic_drop_closer: bool
    emoji_count: int
    concrete_evidence_hits: int  # Numbers, code ticks, paths, percentages, SHAs
    evidence_per_100_words: float
    slop_index: float  # 0 (clean human craft) to 100 (peak LLM slop)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DomTelemetry:
    viewport_width: int
    viewport_height: int
    horizontal_overflow_px: int
    scroll_height_px: int
    external_request_count: int
    console_error_count: int
    broken_image_count: int
    emoji_count: int
    buzzword_hits: list[str]
    gradient_rule_count: int
    blur_glass_count: int
    box_shadow_count: int
    text_word_count: int
    interactive_control_count: int
    empty_whitespace_ratio: float
    dom_slop_index: float  # 0 (clean authored tool) to 100 (generic slop template)
    screenshot_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RubricScore:
    task_id: str
    candidate_id: str
    judge_id: str
    track: Track
    dimensions: dict[str, int]  # 0..4
    weighted_total: float | None  # 0..100, None if any dimension missing
    first_click_prediction: str | None = None
    placeholder_noun_verdict: str | None = None  # "purpose_built" | "mixed" | "generic_template"
    mandatory_deletions: list[str] = field(default_factory=list)
    structural_change: str = ""
    preserve_feature: str = ""
    deduction_citations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PairwiseVerdict:
    task_id: str
    judge_id: str
    candidate_a: str
    candidate_b: str
    winner_ab: Literal["A", "B", "tie"]  # Result when A shown first, B second
    winner_ba: Literal["A", "B", "tie"]  # Result mapped back to original A/B when B shown first
    rationale_ab: str = ""
    rationale_ba: str = ""

    @property
    def consistent(self) -> bool:
        return self.winner_ab == self.winner_ba

    @property
    def resolved_winner(self) -> Literal["A", "B", "tie"]:
        if self.winner_ab == self.winner_ba:
            return self.winner_ab
        return "tie"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["consistent"] = self.consistent
        d["resolved_winner"] = self.resolved_winner
        return d


def compute_weighted_rubric(dimensions: dict[str, int], weights: dict[str, int]) -> float | None:
    """Compute exact ui-craft weighted score = sum(weight * rating) / 4 (0..100)."""
    if not all(k in dimensions for k in weights):
        return None
    total_w = sum(weights.values())
    if total_w <= 0:
        raise ValueError("weights must sum to a positive value")
    raw = sum(weights[k] * dimensions[k] for k in weights)
    for k in weights:
        if not (0 <= dimensions[k] <= 4):
            raise ValueError(f"Dimension {k} rating {dimensions[k]} out of 0..4 bounds")
    return round((raw / 4.0) * (100.0 / total_w), 2)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
