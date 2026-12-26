"""Self-contained Swiss-editorial HTML/SVG and Markdown leaderboard report generator & CLI.

Designed to pass anti-slop-bench's own Playwright DOM telemetry check at 1440x960 and 390x844:
zero external CDNs, zero horizontal overflow, zero gradients/glass/shadows/emojis/buzzwords.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from html import escape
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

from anti_slop_bench.ranking import (
    CalibrationAuditResult,
    EloEntry,
    calibration_audit,
    compute_bradley_terry_elo,
    inter_judge_agreement,
    pairwise_win_matrix,
    position_bias_stats,
)
from anti_slop_bench.schema import PairwiseVerdict, RubricScore, read_jsonl
from anti_slop_bench.tasks_catalog import TASKS_BY_ID

DEFAULT_CONTRACT_PATH = Path(__file__).resolve().parents[2] / "contract" / "rubric_contract.json"

UI_DIM_KEYS: tuple[str, ...] = ("first_action", "coherence", "restraint", "asset_fit")
PROSE_DIM_KEYS: tuple[str, ...] = ("signal_density", "human_cadence", "restraint", "claim_grounding")

DIM_LABELS: dict[str, str] = {
    "first_action": "First Act.",
    "coherence": "Coherence",
    "restraint": "Restraint",
    "asset_fit": "Asset Fit",
    "signal_density": "Signal",
    "human_cadence": "Cadence",
    "claim_grounding": "Grounding",
}


def _load_contract(contract_path: Path | None = None) -> dict[str, Any]:
    path = contract_path or DEFAULT_CONTRACT_PATH
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "pairwise_protocol": {
            "elo_base": 1500.0,
            "elo_scale": 400.0,
            "bootstrap_resamples": 1000,
            "ci_level": 0.95,
            "max_acceptable_position_flip_rate": 0.25,
        }
    }


def _infer_task_track(task_id: str, fallback_map: Mapping[str, str] | None = None) -> str | None:
    if fallback_map and task_id in fallback_map:
        val = fallback_map[task_id]
        if val in ("ui", "prose"):
            return val
    if task_id in TASKS_BY_ID:
        return TASKS_BY_ID[task_id].track
    low = task_id.lower()
    if low.startswith("ui_") or low.startswith("ui-"):
        return "ui"
    if low.startswith("prose_") or low.startswith("prose-"):
        return "prose"
    return None


def _resolve_model_id(
    candidate_id: str,
    known_models: set[str],
    explicit_model_id: str | None = None,
) -> str:
    if explicit_model_id:
        return explicit_model_id
    if candidate_id in known_models:
        return candidate_id
    for sep in ("::", "__", "/"):
        if sep in candidate_id:
            parts = candidate_id.split(sep)
            for part in reversed(parts):
                if part in known_models:
                    return part
    return candidate_id


def load_verdicts_jsonl(path: Path) -> tuple[list[PairwiseVerdict], dict[str, str]]:
    """Load PairwiseVerdict records from JSONL, preserving optional per-task track hints."""
    rows = read_jsonl(path)
    verdicts: list[PairwiseVerdict] = []
    track_hints: dict[str, str] = {}
    for row in rows:
        v = PairwiseVerdict(
            task_id=str(row["task_id"]),
            judge_id=str(row["judge_id"]),
            candidate_a=str(row["candidate_a"]),
            candidate_b=str(row["candidate_b"]),
            winner_ab=row["winner_ab"],
            winner_ba=row["winner_ba"],
            rationale_ab=str(row.get("rationale_ab", "")),
            rationale_ba=str(row.get("rationale_ba", "")),
        )
        verdicts.append(v)
        if row.get("track") in ("ui", "prose"):
            track_hints[v.task_id] = str(row["track"])
    return verdicts, track_hints


def load_rubrics_jsonl(path: Path) -> tuple[list[RubricScore], list[dict[str, Any]]]:
    """Load RubricScore records from JSONL and extract any embedded deterministic telemetry rows."""
    rows = read_jsonl(path)
    rubrics: list[RubricScore] = []
    embedded_tel: list[dict[str, Any]] = []
    for row in rows:
        score = RubricScore(
            task_id=str(row["task_id"]),
            candidate_id=str(row["candidate_id"]),
            judge_id=str(row.get("judge_id", "unknown")),
            track=row["track"],
            dimensions={str(k): int(v) for k, v in (row.get("dimensions") or {}).items()},
            weighted_total=(
                float(row["weighted_total"]) if row.get("weighted_total") is not None else None
            ),
            first_click_prediction=row.get("first_click_prediction"),
            placeholder_noun_verdict=row.get("placeholder_noun_verdict"),
            mandatory_deletions=list(row.get("mandatory_deletions") or []),
            structural_change=str(row.get("structural_change", "")),
            preserve_feature=str(row.get("preserve_feature", "")),
            deduction_citations=list(row.get("deduction_citations") or []),
        )
        rubrics.append(score)

        # Preserve optional model_id / slop_index / dom_slop_index carried in rubric JSONL rows.
        tel_entry: dict[str, Any] = {
            "task_id": score.task_id,
            "candidate_id": score.candidate_id,
            "model_id": row.get("model_id"),
            "track": score.track,
        }
        has_tel = False
        if row.get("slop_index") is not None:
            tel_entry["slop_index"] = float(row["slop_index"])
            has_tel = True
        if row.get("dom_slop_index") is not None:
            tel_entry["dom_slop_index"] = float(row["dom_slop_index"])
            has_tel = True
        nested = row.get("telemetry")
        if isinstance(nested, dict):
            if nested.get("slop_index") is not None:
                tel_entry["slop_index"] = float(nested["slop_index"])
                has_tel = True
            if nested.get("dom_slop_index") is not None:
                tel_entry["dom_slop_index"] = float(nested["dom_slop_index"])
                has_tel = True
        if has_tel or row.get("model_id"):
            embedded_tel.append(tel_entry)
    return rubrics, embedded_tel


def render_markdown_leaderboard(
    entries: Sequence[EloEntry],
    *,
    diagnostics: Mapping[str, Any] | None = None,
    audit: CalibrationAuditResult | None = None,
) -> str:
    """Render Markdown ELO leaderboard table with optional diagnostics & calibration summary."""
    lines = [
        "| Rank | Model | ELO | 95% CI | W / L / T | Matches |",
        "|---:|---|---:|---|---|---:|",
    ]
    for rank, e in enumerate(entries, 1):
        lines.append(
            f"| {rank} | `{e.model_id}` | {e.elo:.1f} | [{e.ci_low:.1f}, {e.ci_high:.1f}] "
            f"| {e.wins:.1f} / {e.losses:.1f} / {e.ties} | {e.matches} |"
        )
    if diagnostics:
        flip = diagnostics.get("flip_rate", 0.0)
        slot_b = diagnostics.get("first_slot_bias", 0.0)
        kappa = diagnostics.get("mean_cohens_kappa")
        alpha = diagnostics.get("krippendorff_alpha")
        kappa_str = f"{kappa:.4f}" if kappa is not None else "n/a"
        alpha_str = f"{alpha:.4f}" if alpha is not None else "n/a"
        lines.append("")
        lines.append(
            f"- **Judge Diagnostics:** flip_rate={flip:.2%}, first_slot_bias={slot_b:+.4f}, "
            f"Cohen's kappa={kappa_str}, Krippendorff's alpha={alpha_str}"
        )
    if audit is not None:
        status = "PASS" if audit.passed else "FAIL"
        margin_str = f"+{audit.elo_margin:.1f}" if audit.elo_margin is not None else "n/a"
        lines.append(
            f"- **Calibration Audit:** {status} (craft-vs-slop ELO margin: {margin_str}, "
            f"flip_rate {audit.flip_rate:.2%} <= {audit.max_acceptable_flip_rate:.2%})"
        )
    return "\n".join(lines) + "\n"


def _aggregate_model_rows(
    entries: Sequence[EloEntry],
    rubrics: Sequence[RubricScore],
    telemetry_rows: Sequence[Mapping[str, Any]],
    *,
    track: str,
) -> list[dict[str, Any]]:
    known_models = {e.model_id for e in entries}
    elo_by_model = {e.model_id: e for e in entries}

    # Build candidate_id -> model_id map from telemetry_rows first.
    cand_to_model: dict[str, str] = {}
    for row in telemetry_rows:
        cid = str(row.get("candidate_id") or "")
        mid = row.get("model_id")
        if cid and mid:
            cand_to_model[cid] = str(mid)

    prose_slops: dict[str, list[float]] = defaultdict(list)
    dom_slops: dict[str, list[float]] = defaultdict(list)
    rubric_totals: dict[str, list[float]] = defaultdict(list)
    dim_buckets: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    deletion_counts: dict[str, list[int]] = defaultdict(list)

    for row in telemetry_rows:
        r_track = row.get("track") or _infer_task_track(str(row.get("task_id", "")))
        if track != "all" and r_track is not None and r_track != track:
            continue
        cid = str(row.get("candidate_id") or row.get("model_id") or "")
        if not cid:
            continue
        mid = _resolve_model_id(cid, known_models, explicit_model_id=row.get("model_id"))
        if row.get("slop_index") is not None:
            prose_slops[mid].append(float(row["slop_index"]))
        if row.get("dom_slop_index") is not None:
            dom_slops[mid].append(float(row["dom_slop_index"]))

    for sc in rubrics:
        if track != "all" and sc.track != track:
            continue
        mid = _resolve_model_id(
            sc.candidate_id,
            known_models,
            explicit_model_id=cand_to_model.get(sc.candidate_id),
        )
        if sc.weighted_total is not None:
            rubric_totals[mid].append(float(sc.weighted_total))
        for k, v in sc.dimensions.items():
            dim_buckets[mid][k].append(int(v))
        deletion_counts[mid].append(len(sc.mandatory_deletions))

    ordered_models = [e.model_id for e in entries]
    extra_models = sorted(
        (set(prose_slops) | set(dom_slops) | set(rubric_totals)) - set(ordered_models)
    )
    all_models = ordered_models + extra_models

    def _mean(vals: Sequence[float | int]) -> float | None:
        return round(sum(vals) / len(vals), 2) if vals else None

    rows: list[dict[str, Any]] = []
    for idx, mid in enumerate(all_models, start=1):
        e = elo_by_model.get(mid)
        dim_means = {k: _mean(v) for k, v in dim_buckets[mid].items()}
        rows.append(
            {
                "rank": idx if e is not None else None,
                "model_id": mid,
                "elo": e.elo if e is not None else None,
                "ci_low": e.ci_low if e is not None else None,
                "ci_high": e.ci_high if e is not None else None,
                "wins": e.wins if e is not None else 0.0,
                "losses": e.losses if e is not None else 0.0,
                "ties": e.ties if e is not None else 0,
                "matches": e.matches if e is not None else 0,
                "mean_slop_index": _mean(prose_slops[mid]),
                "mean_dom_slop_index": _mean(dom_slops[mid]),
                "mean_rubric": _mean(rubric_totals[mid]),
                "dim_means": dim_means,
                "mean_deletions": _mean(deletion_counts[mid]),
            }
        )
    return rows


def build_report_payload(
    verdicts: Sequence[PairwiseVerdict],
    rubrics: Sequence[RubricScore] = (),
    telemetry_rows: Sequence[Mapping[str, Any]] = (),
    *,
    track_hints: Mapping[str, str] | None = None,
    bootstrap_resamples: int = 1000,
    seed: int = 42,
    contract_path: Path | None = None,
) -> dict[str, Any]:
    """Compute per-track Bradley-Terry ELO, win matrices, judge diagnostics, audit, and telemetry tables."""
    contract = _load_contract(contract_path)
    proto = contract.get("pairwise_protocol", {})
    base = float(proto.get("elo_base", 1500.0))
    scale = float(proto.get("elo_scale", 400.0))
    ci_level = float(proto.get("ci_level", 0.95))
    max_flip = float(proto.get("max_acceptable_position_flip_rate", 0.25))

    merged_hints: dict[str, str] = dict(track_hints or {})
    for sc in rubrics:
        merged_hints.setdefault(sc.task_id, sc.track)

    tracks: dict[str, dict[str, Any]] = {}
    for track_key in ("all", "ui", "prose"):
        if track_key == "all":
            t_verdicts = list(verdicts)
            t_rubrics = list(rubrics)
        else:
            t_verdicts = [
                v for v in verdicts if _infer_task_track(v.task_id, merged_hints) == track_key
            ]
            t_rubrics = [r for r in rubrics if r.track == track_key]

        entries = compute_bradley_terry_elo(
            t_verdicts,
            base=base,
            scale=scale,
            bootstrap_resamples=bootstrap_resamples,
            ci_level=ci_level,
            seed=seed,
        )
        bias = position_bias_stats(t_verdicts)
        agreement = inter_judge_agreement(t_verdicts)
        matrix = pairwise_win_matrix(t_verdicts, models=[e.model_id for e in entries])
        audit = calibration_audit(
            t_verdicts,
            entries=entries,
            rubric_scores=t_rubrics,
            contract_path=contract_path,
            max_flip_rate=max_flip,
        )
        model_rows = _aggregate_model_rows(entries, t_rubrics, telemetry_rows, track=track_key)
        tracks[track_key] = {
            "track": track_key,
            "verdict_count": len(t_verdicts),
            "entries": entries,
            "bias": bias,
            "agreement": agreement,
            "matrix": matrix,
            "audit": audit,
            "model_rows": model_rows,
        }

    return {
        "contract": contract,
        "bootstrap_resamples": bootstrap_resamples,
        "seed": seed,
        "tracks": tracks,
    }


def _short_label(text: str, max_len: int = 20) -> str:
    if len(text) <= max_len:
        return text
    if "/" in text:
        tail = text.rsplit("/", 1)[-1]
        if tail:
            text = tail
    return text if len(text) <= max_len else (text[: max_len - 1].rstrip("_- ") + "..")


def _render_forest_svg(entries: Sequence[EloEntry], *, track_label: str, base_elo: float = 1500.0) -> str:
    """Render inline SVG Bradley-Terry ELO forest plot with 95% bootstrap CI whiskers."""
    if not entries:
        return (
            '<div class="empty-note">'
            f"No pairwise verdicts recorded for {escape(track_label)}."
            "</div>"
        )

    width = 660
    left_pad = 186
    right_pad = 166
    top_pad = 34
    bottom_pad = 42
    row_h = 44
    plot_w = width - left_pad - right_pad
    height = top_pad + len(entries) * row_h + bottom_pad

    all_vals = [base_elo]
    for e in entries:
        all_vals.extend([e.ci_low, e.elo, e.ci_high])
    lo_raw = min(all_vals)
    hi_raw = max(all_vals)
    span = max(120.0, hi_raw - lo_raw)
    xmin = math.floor((lo_raw - span * 0.10) / 50.0) * 50.0
    xmax = math.ceil((hi_raw + span * 0.10) / 50.0) * 50.0
    if xmax <= xmin:
        xmin, xmax = base_elo - 100.0, base_elo + 100.0

    def x_pos(val: float) -> float:
        return left_pad + ((val - xmin) / (xmax - xmin)) * plot_w

    # Axis ticks (~5 readable intervals)
    raw_step = (xmax - xmin) / 4.5
    nice_steps = (25.0, 50.0, 100.0, 200.0, 250.0, 500.0, 1000.0)
    tick_step = next((s for s in nice_steps if s >= raw_step), math.ceil(raw_step / 500.0) * 500.0)
    ticks: list[float] = []
    t = math.ceil(xmin / tick_step) * tick_step
    while t <= xmax + 1e-6:
        ticks.append(t)
        t += tick_step

    parts: list[str] = [
        f'<svg class="chart-svg" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Bradley-Terry ELO forest plot for {escape(track_label)}">',
        f"<title>Bradley-Terry ELO Forest Plot ({escape(track_label)})</title>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#FFFFFF"/>',
    ]

    # 1. Row background stripes FIRST so gridlines render cleanly over them.
    y_top = top_pad
    y_bot = height - bottom_pad
    for idx, e in enumerate(entries):
        ry = top_pad + idx * row_h
        row_bg = "#FAF9F5" if idx % 2 == 1 else "#FFFFFF"
        parts.append(
            f'<rect x="0" y="{ry:.1f}" width="{width}" height="{row_h}" fill="{row_bg}"/>'
        )
        parts.append(
            f'<line x1="0" y1="{ry + row_h:.1f}" x2="{width}" y2="{ry + row_h:.1f}" '
            'stroke="#ECEAE3" stroke-width="1"/>'
        )
    parts.append(
        f'<line x1="0" y1="{y_top}" x2="{width}" y2="{y_top}" stroke="#D6D3CA" stroke-width="1"/>'
    )

    # 2. Vertical axis gridlines + explicit 1500 base ELO reference line.
    for tk in ticks:
        tx = x_pos(tk)
        parts.append(
            f'<line x1="{tx:.1f}" y1="{y_top}" x2="{tx:.1f}" y2="{y_bot}" '
            'stroke="#E5E2D9" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{tx:.1f}" y="{y_bot + 18}" text-anchor="middle" '
            f'fill="#555962" font-size="11.5" font-family="ui-monospace,Menlo,monospace">{int(tk)}</text>'
        )

    if xmin <= base_elo <= xmax:
        bx = x_pos(base_elo)
        parts.append(
            f'<line x1="{bx:.1f}" y1="{y_top - 4}" x2="{bx:.1f}" y2="{y_bot}" '
            'stroke="#C63A2B" stroke-width="1.2" stroke-dasharray="3 3"/>'
        )
        parts.append(
            f'<text x="{bx:.1f}" y="{y_top - 10}" text-anchor="middle" fill="#C63A2B" '
            f'font-size="10.5" font-weight="700" font-family="ui-monospace,Menlo,monospace">'
            f"BASE {int(base_elo)}</text>"
        )

    parts.append(
        f'<text x="{left_pad + plot_w / 2:.1f}" y="{height - 6}" text-anchor="middle" '
        'fill="#555962" font-size="10.5" letter-spacing="0.06em" '
        'font-family="Helvetica Neue,Helvetica,Arial,sans-serif">BRADLEY-TERRY ELO (95% BOOTSTRAP CI)</text>'
    )

    # 3. Foreground labels, whiskers, point estimates, and tabular readouts.
    n_rows = len(entries)
    for idx, e in enumerate(entries):
        cy = top_pad + idx * row_h + row_h / 2.0
        parts.append(f'<g class="model-row-svg" data-model="{escape(e.model_id)}">')
        parts.append(
            f'<text x="8" y="{cy + 4.5:.1f}" fill="#7A7E87" font-size="11.5" '
            f'font-family="ui-monospace,Menlo,monospace">{idx + 1:02d}</text>'
        )
        parts.append(
            f'<text x="32" y="{cy + 4.5:.1f}" fill="#16181D" font-size="12.5" font-weight="600" '
            f'font-family="Helvetica Neue,Helvetica,Arial,sans-serif">{escape(_short_label(e.model_id, 21))}'
            f"<title>{escape(e.model_id)}</title></text>"
        )

        x_lo = x_pos(e.ci_low)
        x_mid = x_pos(e.elo)
        x_hi = x_pos(e.ci_high)
        if idx == 0:
            accent = "#C63A2B"
        elif idx == n_rows - 1 and n_rows > 2:
            accent = "#6E737D"
        else:
            accent = "#16181D"

        parts.append(
            f'<line x1="{x_lo:.1f}" y1="{cy:.1f}" x2="{x_hi:.1f}" y2="{cy:.1f}" '
            f'stroke="{accent}" stroke-width="2.2"/>'
        )
        parts.append(
            f'<line x1="{x_lo:.1f}" y1="{cy - 6:.1f}" x2="{x_lo:.1f}" y2="{cy + 6:.1f}" '
            f'stroke="{accent}" stroke-width="1.6"/>'
        )
        parts.append(
            f'<line x1="{x_hi:.1f}" y1="{cy - 6:.1f}" x2="{x_hi:.1f}" y2="{cy + 6:.1f}" '
            f'stroke="{accent}" stroke-width="1.6"/>'
        )
        parts.append(
            f'<circle cx="{x_mid:.1f}" cy="{cy:.1f}" r="5.2" fill="{accent}" stroke="#FFFFFF" stroke-width="1.5">'
            f"<title>{escape(e.model_id)}: ELO {e.elo:.1f} [{e.ci_low:.1f}, {e.ci_high:.1f}], "
            f"W/L/T {e.wins:.1f}/{e.losses:.1f}/{e.ties}</title></circle>"
        )

        parts.append(
            f'<text x="{width - right_pad + 10}" y="{cy + 4.5:.1f}" fill="#16181D" font-size="12" '
            f'font-weight="700" font-family="ui-monospace,Menlo,monospace">{e.elo:.1f}</text>'
        )
        parts.append(
            f'<text x="{width - right_pad + 68}" y="{cy + 4.5:.1f}" fill="#555962" font-size="11" '
            f'font-family="ui-monospace,Menlo,monospace">[{e.ci_low:.0f}, {e.ci_high:.0f}]</text>'
        )
        parts.append("</g>")

    parts.append("</svg>")
    return "\n".join(parts)


def _heatmap_cell_colors(rate: float | None) -> tuple[str, str]:
    """Return (fill_hex, text_hex) for a 0..1 win-rate cell using a flat Swiss diverging ramp."""
    if rate is None:
        return "#ECEAE3", "#7A7E87"
    if rate >= 0.80:
        return "#234C6B", "#FFFFFF"
    if rate >= 0.65:
        return "#4F7D9E", "#FFFFFF"
    if rate >= 0.55:
        return "#CBDCE8", "#16181D"
    if rate > 0.45:
        return "#F3F1EA", "#16181D"
    if rate > 0.35:
        return "#F3DCD7", "#16181D"
    if rate > 0.20:
        return "#DE9C93", "#16181D"
    return "#C63A2B", "#FFFFFF"


def _render_win_matrix_svg(matrix: Mapping[str, Any], *, track_label: str) -> str:
    """Render head-to-head pairwise win-rate heatmap as responsive inline SVG."""
    models: list[str] = list(matrix.get("models") or [])
    if not models:
        return (
            '<div class="empty-note">'
            f"No head-to-head matchups available for {escape(track_label)}."
            "</div>"
        )

    win_rate = matrix["win_rate"]
    matches = matrix["matches"]
    n = len(models)

    label_w = 152
    top_h = 54
    cell = max(54, min(72, int(360 / max(n, 1))))
    pad_r = 16
    pad_b = 18
    width = label_w + n * cell + pad_r
    height = top_h + n * cell + pad_b

    parts: list[str] = [
        f'<svg class="chart-svg matrix-svg" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Head-to-head pairwise win-rate matrix for {escape(track_label)}">',
        f"<title>Head-to-Head Win-Rate Matrix ({escape(track_label)})</title>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#FFFFFF"/>',
        '<text x="8" y="22" fill="#555962" font-size="10" letter-spacing="0.05em" '
        'font-family="Helvetica Neue,Helvetica,Arial,sans-serif">ROW VS COL</text>',
        '<text x="8" y="36" fill="#7A7E87" font-size="9.5" '
        'font-family="ui-monospace,Menlo,monospace">win % (n)</text>',
    ]

    # Column headers
    for c_idx, col_m in enumerate(models):
        cx = label_w + c_idx * cell + cell / 2.0
        parts.append(
            f'<text x="{cx:.1f}" y="{top_h - 14}" text-anchor="middle" fill="#16181D" '
            f'font-size="10.5" font-weight="600" font-family="Helvetica Neue,Helvetica,Arial,sans-serif">'
            f"{escape(_short_label(col_m, 10))}<title>{escape(col_m)}</title></text>"
        )

    # Rows + cells
    for r_idx, row_m in enumerate(models):
        ry = top_h + r_idx * cell
        parts.append(
            f'<text x="{label_w - 10}" y="{ry + cell / 2.0 + 4:.1f}" text-anchor="end" fill="#16181D" '
            f'font-size="11" font-weight="600" font-family="Helvetica Neue,Helvetica,Arial,sans-serif">'
            f"{escape(_short_label(row_m, 20))}<title>{escape(row_m)}</title></text>"
        )
        for c_idx, col_m in enumerate(models):
            cx = label_w + c_idx * cell
            rate = win_rate[row_m][col_m]
            cnt = int(matches[row_m][col_m])
            fill, ink = _heatmap_cell_colors(rate)
            parts.append(
                f'<rect x="{cx + 1}" y="{ry + 1}" width="{cell - 2}" height="{cell - 2}" '
                f'fill="{fill}" stroke="#D6D3CA" stroke-width="1">'
                f"<title>{escape(row_m)} vs {escape(col_m)}: "
                + (f"{rate * 100:.1f}% ({cnt} matches)" if rate is not None else "n/a")
                + "</title></rect>"
            )
            if row_m == col_m:
                parts.append(
                    f'<text x="{cx + cell / 2.0:.1f}" y="{ry + cell / 2.0 + 4:.1f}" '
                    f'text-anchor="middle" fill="{ink}" font-size="12" '
                    'font-family="ui-monospace,Menlo,monospace">--</text>'
                )
            elif rate is None:
                parts.append(
                    f'<text x="{cx + cell / 2.0:.1f}" y="{ry + cell / 2.0 + 4:.1f}" '
                    f'text-anchor="middle" fill="{ink}" font-size="10" '
                    'font-family="ui-monospace,Menlo,monospace">0</text>'
                )
            else:
                parts.append(
                    f'<text x="{cx + cell / 2.0:.1f}" y="{ry + cell / 2.0 - 1:.1f}" '
                    f'text-anchor="middle" fill="{ink}" font-size="12" font-weight="700" '
                    f'font-family="ui-monospace,Menlo,monospace">{rate * 100:.0f}%</text>'
                )
                parts.append(
                    f'<text x="{cx + cell / 2.0:.1f}" y="{ry + cell / 2.0 + 13:.1f}" '
                    f'text-anchor="middle" fill="{ink}" font-size="9.5" opacity="0.88" '
                    f'font-family="ui-monospace,Menlo,monospace">n={cnt}</text>'
                )

    parts.append("</svg>")
    return "\n".join(parts)


def _render_diagnostics_bar(
    bias: Mapping[str, float],
    agreement: Mapping[str, Any],
    audit: CalibrationAuditResult,
) -> str:
    """Render Swiss-editorial judge diagnostics strip with inline SVG indicators."""
    flip_rate = float(bias.get("flip_rate", 0.0))
    first_bias = float(bias.get("first_slot_bias", 0.0))
    max_flip = audit.max_acceptable_flip_rate
    kappa = agreement.get("mean_cohens_kappa")
    alpha = agreement.get("krippendorff_alpha")
    n_judges = int(agreement.get("num_judges", 0))

    flip_fill = "#234C6B" if flip_rate <= max_flip else "#C63A2B"
    flip_pct_w = min(100.0, max(0.0, flip_rate * 100.0))
    thresh_x = min(100.0, max(0.0, max_flip * 100.0))

    # First-slot bias spans [-0.5, +0.5]; center at 50%.
    bias_center = 50.0
    bias_x = max(0.0, min(100.0, 50.0 + first_bias * 100.0))
    bar_x = min(bias_center, bias_x)
    bar_w = abs(bias_x - bias_center)
    bias_fill = "#234C6B" if abs(first_bias) <= 0.15 else "#C63A2B"

    kappa_str = f"{kappa:.3f}" if kappa is not None else "n/a"
    alpha_str = f"{alpha:.3f}" if alpha is not None else "n/a"
    agree_note = (
        f"{n_judges} judges, {agreement.get('shared_items', 0)} shared pairs"
        if n_judges >= 2
        else "Single judge (add >=2 judges for kappa/alpha)"
    )

    audit_cls = "badge-pass" if audit.passed else "badge-fail"
    audit_txt = "CALIBRATION PASS" if audit.passed else "CALIBRATION FAIL"
    margin_txt = (
        f"craft vs slop: {audit.elo_margin:+.1f} ELO"
        if audit.elo_margin is not None
        else "craft/slop controls incomplete"
    )

    return f"""
    <div class="diag-grid">
      <div class="diag-card">
        <div class="diag-label">POSITION-BIAS FLIP RATE</div>
        <div class="diag-value">{flip_rate * 100:.1f}% <span class="diag-sub">/ max {max_flip * 100:.0f}%</span></div>
        <svg class="mini-bar" viewBox="0 0 100 10" preserveAspectRatio="none" role="img" aria-label="Flip rate bar">
          <rect x="0" y="2" width="100" height="6" fill="#ECEAE3"/>
          <rect x="0" y="2" width="{flip_pct_w:.1f}" height="6" fill="{flip_fill}"/>
          <line x1="{thresh_x:.1f}" y1="0" x2="{thresh_x:.1f}" y2="10" stroke="#16181D" stroke-width="1.4"/>
        </svg>
      </div>
      <div class="diag-card">
        <div class="diag-label">FIRST-SLOT BIAS</div>
        <div class="diag-value">{first_bias:+.3f} <span class="diag-sub">(-0.50 to +0.50)</span></div>
        <svg class="mini-bar" viewBox="0 0 100 10" preserveAspectRatio="none" role="img" aria-label="First-slot bias bar">
          <rect x="0" y="2" width="100" height="6" fill="#ECEAE3"/>
          <rect x="{bar_x:.1f}" y="2" width="{max(bar_w, 1.0):.1f}" height="6" fill="{bias_fill}"/>
          <line x1="50" y1="0" x2="50" y2="10" stroke="#16181D" stroke-width="1.2"/>
        </svg>
      </div>
      <div class="diag-card">
        <div class="diag-label">INTER-JUDGE AGREEMENT</div>
        <div class="diag-value">kappa {kappa_str} <span class="diag-sep">|</span> alpha {alpha_str}</div>
        <div class="diag-meta">{escape(agree_note)}</div>
      </div>
      <div class="diag-card">
        <div class="diag-label">CONTROL GATE</div>
        <div class="diag-value"><span class="badge {audit_cls}">{audit_txt}</span></div>
        <div class="diag-meta">{escape(margin_txt)}</div>
      </div>
    </div>
    """


def _fmt_opt(val: float | None, decimals: int = 1) -> str:
    if val is None:
        return "--"
    return f"{val:.{decimals}f}"


def _render_telemetry_table(rows: Sequence[Mapping[str, Any]], *, track: str) -> str:
    """Render Table 3: Per-model deterministic telemetry & rubric dimension breakdown."""
    if not rows:
        return '<div class="empty-note">No model telemetry rows for this track.</div>'

    dim_keys = (
        UI_DIM_KEYS
        if track == "ui"
        else PROSE_DIM_KEYS
        if track == "prose"
        else ("first_action", "coherence", "signal_density", "human_cadence", "restraint", "asset_fit", "claim_grounding")
    )
    # Only render dimension columns that actually have data in `all` track (keeps table crisp).
    if track == "all":
        active_dims = [
            k for k in dim_keys if any(r["dim_means"].get(k) is not None for r in rows)
        ]
        if not active_dims:
            active_dims = list(UI_DIM_KEYS)
    else:
        active_dims = list(dim_keys)

    dim_headers = "".join(
        f'<th class="num">{escape(DIM_LABELS[k])}<br><span class="th-sub">0-4</span></th>'
        for k in active_dims
    )

    body_rows: list[str] = []
    for r in rows:
        mid = str(r["model_id"])
        elo_num = r["elo"]
        elo_sort = f"{elo_num:.2f}" if elo_num is not None else "-1"
        slop_sort = f"{r['mean_slop_index']:.2f}" if r["mean_slop_index"] is not None else "999"
        dom_sort = f"{r['mean_dom_slop_index']:.2f}" if r["mean_dom_slop_index"] is not None else "999"
        rub_sort = f"{r['mean_rubric']:.2f}" if r["mean_rubric"] is not None else "-1"
        del_sort = f"{r['mean_deletions']:.2f}" if r["mean_deletions"] is not None else "999"

        elo_cell = (
            f"<strong>{r['elo']:.1f}</strong> "
            f"<span class=\"ci-cell\">[{r['ci_low']:.0f}, {r['ci_high']:.0f}]</span>"
            if elo_num is not None
            else "--"
        )
        dim_cells = "".join(
            f'<td class="num">{_fmt_opt(r["dim_means"].get(k), 2)}</td>' for k in active_dims
        )
        body_rows.append(
            f'<tr class="model-row" data-model="{escape(mid)}" '
            f'data-sort-model="{escape(mid.lower())}" '
            f'data-sort-elo="{elo_sort}" '
            f'data-sort-slop="{slop_sort}" '
            f'data-sort-dom="{dom_sort}" '
            f'data-sort-rubric="{rub_sort}" '
            f'data-sort-del="{del_sort}">'
            f'<td class="model-cell"><code>{escape(mid)}</code></td>'
            f'<td class="num">{elo_cell}</td>'
            f'<td class="num">{_fmt_opt(r["mean_slop_index"], 1)}</td>'
            f'<td class="num">{_fmt_opt(r["mean_dom_slop_index"], 1)}</td>'
            f'<td class="num">{_fmt_opt(r["mean_rubric"], 1)}</td>'
            f"{dim_cells}"
            f'<td class="num">{_fmt_opt(r["mean_deletions"], 2)}</td>'
            "</tr>"
        )

    return f"""
    <div class="table-scroll">
      <table class="telemetry-table" data-sortable-table="true">
        <thead>
          <tr>
            <th><button type="button" class="sort-btn" data-sort-key="model" data-sort-type="str">Model</button></th>
            <th class="num"><button type="button" class="sort-btn" data-sort-key="elo" data-sort-type="num">ELO (95% CI)</button></th>
            <th class="num"><button type="button" class="sort-btn" data-sort-key="slop" data-sort-type="num">Prose Slop<br><span class="th-sub">0-100</span></button></th>
            <th class="num"><button type="button" class="sort-btn" data-sort-key="dom" data-sort-type="num">DOM Slop<br><span class="th-sub">0-100</span></button></th>
            <th class="num"><button type="button" class="sort-btn" data-sort-key="rubric" data-sort-type="num">Rubric<br><span class="th-sub">0-100</span></button></th>
            {dim_headers}
            <th class="num"><button type="button" class="sort-btn" data-sort-key="del" data-sort-type="num">Avg Del.<br><span class="th-sub">count</span></button></th>
          </tr>
        </thead>
        <tbody>
          {"".join(body_rows)}
        </tbody>
      </table>
    </div>
    """


def _render_html_from_payload(payload: Mapping[str, Any], *, title: str) -> str:
    """Render self-contained Swiss-editorial HTML/SVG report from a precomputed report payload."""
    bootstrap_resamples = int(payload["bootstrap_resamples"])
    seed = int(payload["seed"])
    proto = payload["contract"].get("pairwise_protocol", {})
    base_elo = float(proto.get("elo_base", 1500.0))

    track_meta = (
        ("all", "All Tracks"),
        ("ui", "UI Craft"),
        ("prose", "Technical Prose"),
    )

    tab_buttons: list[str] = []
    panels: list[str] = []
    for t_key, t_label in track_meta:
        t_data = payload["tracks"][t_key]
        count = int(t_data["verdict_count"])
        is_active = t_key == "all"
        active_cls = " tab-active" if is_active else ""
        pressed = "true" if is_active else "false"
        tab_buttons.append(
            f'<button type="button" class="track-tab{active_cls}" '
            f'data-track-btn="{t_key}" aria-pressed="{pressed}">'
            f'{escape(t_label)} <span class="tab-count">{count}</span></button>'
        )

        hidden_attr = "" if is_active else " hidden"
        forest_svg = _render_forest_svg(t_data["entries"], track_label=t_label, base_elo=base_elo)
        matrix_svg = _render_win_matrix_svg(t_data["matrix"], track_label=t_label)
        diag_bar = _render_diagnostics_bar(t_data["bias"], t_data["agreement"], t_data["audit"])
        tel_table = _render_telemetry_table(t_data["model_rows"], track=t_key)

        panels.append(
            f'<section class="track-panel" data-track-panel="{t_key}"{hidden_attr}>'
            f"{diag_bar}"
            '<div class="two-col">'
            '<article class="panel-card">'
            '<header class="card-head">'
            '<div class="card-kicker">FIG. 01</div>'
            f"<h2>Bradley-Terry ELO Forest Plot — {escape(t_label)}</h2>"
            f'<p class="card-note">L2-regularized MLE over position-swapped verdicts; '
            f"{bootstrap_resamples:,} bootstrap resamples (seed {seed}), 95% CIs.</p>"
            "</header>"
            f'<div class="svg-frame">{forest_svg}</div>'
            "</article>"
            '<article class="panel-card">'
            '<header class="card-head">'
            '<div class="card-kicker">FIG. 02</div>'
            f"<h2>Head-to-Head Pairwise Win Matrix — {escape(t_label)}</h2>"
            '<p class="card-note">Row model win share vs. column model; order-flipped pairs '
            "resolve to ties (0.5 each) and are counted in flip rate above.</p>"
            "</header>"
            f'<div class="svg-frame">{matrix_svg}</div>'
            "</article>"
            "</div>"
            '<article class="panel-card table-card">'
            '<header class="card-head">'
            '<div class="card-kicker">TBL. 03</div>'
            f"<h2>Deterministic Telemetry &amp; Rubric Breakdown — {escape(t_label)}</h2>"
            '<p class="card-note">Lower Prose Slop and DOM Slop indices indicate cleaner craft; '
            "rubric dimensions follow the 0-4 contract scale. Click column headers to sort.</p>"
            "</header>"
            f"{tel_table}"
            "</article>"
            "</section>"
        )

    total_verdicts = int(payload["tracks"]["all"]["verdict_count"])
    total_models = len(payload["tracks"]["all"]["entries"])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escape(title)}</title>
  <style>
    *, *::before, *::after {{ box-sizing: border-box; }}
    html, body {{
      margin: 0;
      padding: 0;
      background: #F6F5F0;
      color: #16181D;
      font-family: "Helvetica Neue", Helvetica, Arial, -apple-system, BlinkMacSystemFont, sans-serif;
      font-size: 14px;
      line-height: 1.45;
      -webkit-font-smoothing: antialiased;
    }}
    .page {{
      max-width: 1220px;
      margin: 0 auto;
      padding: 20px 24px 44px;
    }}
    .masthead {{
      border-top: 3px solid #16181D;
      border-bottom: 1px solid #D6D3CA;
      padding: 14px 0 16px;
      margin-bottom: 16px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-end;
      gap: 12px 20px;
    }}
    .masthead-main {{ min-width: 0; flex: 1 1 320px; }}
    .eyebrow {{
      font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
      font-size: 11px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: #B02E20;
      font-weight: 700;
      margin-bottom: 4px;
    }}
    h1 {{
      margin: 0;
      font-size: 26px;
      line-height: 1.15;
      letter-spacing: -0.02em;
      font-weight: 700;
    }}
    .subtitle {{
      margin: 6px 0 0;
      color: #555962;
      font-size: 13px;
      max-width: 68ch;
    }}
    .track-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      align-items: center;
    }}
    .track-tab {{
      appearance: none;
      border: 1px solid #16181D;
      background: #FFFFFF;
      color: #16181D;
      font: 600 12px/1 "Helvetica Neue", Helvetica, Arial, sans-serif;
      padding: 10px 14px;
      min-height: 36px;
      min-width: 36px;
      cursor: pointer;
      letter-spacing: 0.02em;
    }}
    .track-tab:hover {{ background: #ECEAE3; }}
    .track-tab.tab-active {{
      background: #16181D;
      color: #FFFFFF;
    }}
    .tab-count {{
      font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
      font-size: 11px;
      opacity: 0.8;
      margin-left: 4px;
    }}
    .diag-grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 16px;
    }}
    .diag-card {{
      background: #FFFFFF;
      border: 1px solid #D6D3CA;
      padding: 12px 14px;
      min-width: 0;
    }}
    .diag-label {{
      font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
      font-size: 10px;
      letter-spacing: 0.07em;
      color: #555962;
      margin-bottom: 5px;
    }}
    .diag-value {{
      font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
      font-size: 16px;
      font-weight: 700;
      color: #16181D;
      font-variant-numeric: tabular-nums;
      overflow-wrap: anywhere;
    }}
    .diag-sub {{
      font-size: 11px;
      font-weight: 400;
      color: #555962;
    }}
    .diag-sep {{ color: #555962; margin: 0 3px; }}
    .diag-meta {{
      margin-top: 5px;
      font-size: 11.5px;
      color: #555962;
    }}
    .mini-bar {{
      display: block;
      width: 100%;
      height: 10px;
      margin-top: 7px;
    }}
    .badge {{
      display: inline-block;
      font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
      font-size: 11px;
      font-weight: 700;
      padding: 3px 7px;
      letter-spacing: 0.04em;
    }}
    .badge-pass {{ background: #E3EFE8; color: #1A5634; border: 1px solid #9EC4AD; }}
    .badge-fail {{ background: #F7E2DF; color: #992216; border: 1px solid #D9958D; }}
    .two-col {{
      display: grid;
      grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr);
      gap: 14px;
      margin-bottom: 14px;
    }}
    .panel-card {{
      background: #FFFFFF;
      border: 1px solid #D6D3CA;
      padding: 14px 16px 16px;
      min-width: 0;
    }}
    .table-card {{ margin-bottom: 16px; }}
    .card-head {{
      border-bottom: 1px solid #ECEAE3;
      padding-bottom: 10px;
      margin-bottom: 12px;
    }}
    .card-kicker {{
      font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
      font-size: 10px;
      letter-spacing: 0.08em;
      color: #B02E20;
      font-weight: 700;
      margin-bottom: 3px;
    }}
    h2 {{
      margin: 0;
      font-size: 16px;
      line-height: 1.25;
      font-weight: 700;
    }}
    .card-note {{
      margin: 4px 0 0;
      font-size: 12px;
      color: #555962;
    }}
    .svg-frame {{ width: 100%; max-width: 100%; }}
    .chart-svg {{ width: 100%; height: auto; display: block; max-width: 100%; }}
    .empty-note {{
      padding: 18px 12px;
      border: 1px dashed #D6D3CA;
      color: #555962;
      font-size: 13px;
      background: #FAF9F5;
    }}
    .table-scroll {{
      width: 100%;
      max-width: 100%;
      overflow-x: auto;
      -webkit-overflow-scrolling: touch;
    }}
    .telemetry-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 12.5px;
      font-variant-numeric: tabular-nums;
    }}
    .telemetry-table th, .telemetry-table td {{
      padding: 8px 9px;
      border-bottom: 1px solid #ECEAE3;
      text-align: left;
      white-space: nowrap;
    }}
    .telemetry-table thead th {{
      background: #FAF9F5;
      border-bottom: 2px solid #16181D;
      font-size: 11px;
      font-weight: 700;
      color: #16181D;
      vertical-align: bottom;
    }}
    .telemetry-table th.num, .telemetry-table td.num {{
      text-align: right;
      font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
    }}
    .telemetry-table tbody tr:hover {{ background: #FAF9F5; }}
    .telemetry-table tbody tr.row-selected {{ background: #F5EBE8; }}
    .model-cell code {{
      font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
      font-size: 12px;
      font-weight: 600;
    }}
    .ci-cell {{ color: #555962; font-size: 11px; font-weight: 400; }}
    .th-sub {{ font-weight: 400; color: #555962; font-size: 10px; }}
    .sort-btn {{
      appearance: none;
      border: 0;
      background: transparent;
      color: inherit;
      font: inherit;
      padding: 6px 4px;
      min-height: 34px;
      min-width: 34px;
      cursor: pointer;
      text-align: inherit;
      display: inline-flex;
      flex-direction: column;
      align-items: flex-start;
      justify-content: center;
      gap: 2px;
    }}
    .telemetry-table th.num .sort-btn {{ align-items: flex-end; }}
    .sort-btn:hover {{ color: #C63A2B; }}
    .sort-btn[data-dir="asc"]::after {{ content: " ^"; color: #C63A2B; }}
    .sort-btn[data-dir="desc"]::after {{ content: " v"; color: #C63A2B; }}
    .report-foot {{
      border-top: 1px solid #D6D3CA;
      padding-top: 10px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 8px;
      font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
      font-size: 11px;
      color: #555962;
    }}
    @media (max-width: 960px) {{
      .diag-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .two-col {{ grid-template-columns: minmax(0, 1fr); }}
    }}
    @media (max-width: 600px) {{
      .page {{ padding: 12px 12px 28px; }}
      h1 {{ font-size: 21px; }}
      .diag-grid {{ grid-template-columns: minmax(0, 1fr); }}
      .panel-card {{ padding: 12px; }}
      .track-tab {{ padding: 9px 12px; min-height: 36px; font-size: 11.5px; }}
    }}
  </style>
</head>
<body>
  <main class="page">
    <header class="masthead">
      <div class="masthead-main">
        <div class="eyebrow">ANTI-SLOP-BENCH // BLIND PAIRWISE &amp; TELEMETRY REPORT</div>
        <h1>{escape(title)}</h1>
        <p class="subtitle">Position-swapped blind judging paired with deterministic DOM and prose telemetry across {total_models} models and {total_verdicts} swapped pairs.</p>
      </div>
      <nav class="track-bar" aria-label="Track filter">
        {"".join(tab_buttons)}
      </nav>
    </header>
    {"".join(panels)}
    <footer class="report-foot">
      <span>Protocol: screenshots-only UI judge + A/B &amp; B/A swap</span>
      <span>Bootstrap: {bootstrap_resamples:,} resamples (seed {seed}) | Offline self-contained HTML</span>
    </footer>
  </main>
  <script>
    (function () {{
      var buttons = Array.prototype.slice.call(document.querySelectorAll("[data-track-btn]"));
      var panels = Array.prototype.slice.call(document.querySelectorAll("[data-track-panel]"));

      function setTrack(trackKey) {{
        buttons.forEach(function (btn) {{
          var active = btn.getAttribute("data-track-btn") === trackKey;
          btn.classList.toggle("tab-active", active);
          btn.setAttribute("aria-pressed", active ? "true" : "false");
        }});
        panels.forEach(function (panel) {{
          var match = panel.getAttribute("data-track-panel") === trackKey;
          if (match) {{
            panel.removeAttribute("hidden");
          }} else {{
            panel.setAttribute("hidden", "");
          }}
        }});
      }}

      buttons.forEach(function (btn) {{
        btn.addEventListener("click", function () {{
          setTrack(btn.getAttribute("data-track-btn"));
        }});
      }});

      var tables = Array.prototype.slice.call(document.querySelectorAll('[data-sortable-table="true"]'));
      tables.forEach(function (table) {{
        var tbody = table.querySelector("tbody");
        var sortBtns = Array.prototype.slice.call(table.querySelectorAll(".sort-btn"));
        sortBtns.forEach(function (btn) {{
          btn.addEventListener("click", function () {{
            var key = btn.getAttribute("data-sort-key");
            var kind = btn.getAttribute("data-sort-type");
            var prev = btn.getAttribute("data-dir");
            var nextDir = prev === "desc" ? "asc" : "desc";
            sortBtns.forEach(function (b) {{ b.removeAttribute("data-dir"); }});
            btn.setAttribute("data-dir", nextDir);

            var rows = Array.prototype.slice.call(tbody.querySelectorAll("tr"));
            rows.sort(function (a, b) {{
              var av = a.getAttribute("data-sort-" + key) || "";
              var bv = b.getAttribute("data-sort-" + key) || "";
              var cmp = kind === "num" ? (parseFloat(av) - parseFloat(bv)) : av.localeCompare(bv);
              return nextDir === "asc" ? cmp : -cmp;
            }});
            rows.forEach(function (r) {{ tbody.appendChild(r); }});
          }});
        }});

        tbody.addEventListener("click", function (ev) {{
          var row = ev.target && ev.target.closest ? ev.target.closest("tr.model-row") : null;
          if (!row) return;
          var wasSelected = row.classList.contains("row-selected");
          Array.prototype.slice.call(tbody.querySelectorAll("tr.row-selected")).forEach(function (el) {{
            el.classList.remove("row-selected");
          }});
          if (!wasSelected) {{
            row.classList.add("row-selected");
          }}
        }});
      }});
    }})();
  </script>
</body>
</html>
"""


def render_html_report(
    verdicts: Sequence[PairwiseVerdict],
    rubrics: Sequence[RubricScore] = (),
    telemetry_rows: Sequence[Mapping[str, Any]] = (),
    *,
    track_hints: Mapping[str, str] | None = None,
    title: str = "anti-slop-bench Leaderboard",
    bootstrap_resamples: int = 1000,
    seed: int = 42,
    contract_path: Path | None = None,
) -> str:
    """Render a 100% self-contained Swiss-editorial HTML/SVG interactive leaderboard report."""
    payload = build_report_payload(
        verdicts,
        rubrics,
        telemetry_rows,
        track_hints=track_hints,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
        contract_path=contract_path,
    )
    return _render_html_from_payload(payload, title=title)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m anti_slop_bench.report",
        description="Generate self-contained Swiss-editorial HTML/SVG and Markdown leaderboards.",
    )
    parser.add_argument("--verdicts", type=Path, required=True, help="Path to PairwiseVerdict JSONL")
    parser.add_argument("--rubrics", type=Path, default=None, help="Optional path to RubricScore JSONL")
    parser.add_argument("--telemetry", type=Path, default=None, help="Optional path to telemetry JSONL")
    parser.add_argument("--html", type=Path, default=None, help="Output path for self-contained HTML report")
    parser.add_argument("--md", type=Path, default=None, help="Output path for Markdown leaderboard")
    parser.add_argument("--bootstrap", type=int, default=1000, help="Bootstrap resamples (default: 1000)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    parser.add_argument("--contract", type=Path, default=None, help="Path to rubric_contract.json")
    parser.add_argument("--title", type=str, default="anti-slop-bench Leaderboard", help="Report title")
    args = parser.parse_args(argv)

    verdicts, track_hints = load_verdicts_jsonl(args.verdicts)
    rubrics: list[RubricScore] = []
    telemetry_rows: list[dict[str, Any]] = []
    if args.rubrics is not None:
        rubrics, embedded_tel = load_rubrics_jsonl(args.rubrics)
        telemetry_rows.extend(embedded_tel)
    if args.telemetry is not None:
        telemetry_rows.extend(read_jsonl(args.telemetry))

    payload = build_report_payload(
        verdicts,
        rubrics,
        telemetry_rows,
        track_hints=track_hints,
        bootstrap_resamples=args.bootstrap,
        seed=args.seed,
        contract_path=args.contract,
    )
    all_track = payload["tracks"]["all"]
    diag_summary = {
        **all_track["bias"],
        "mean_cohens_kappa": all_track["agreement"]["mean_cohens_kappa"],
        "krippendorff_alpha": all_track["agreement"]["krippendorff_alpha"],
    }
    md_text = render_markdown_leaderboard(
        all_track["entries"],
        diagnostics=diag_summary,
        audit=all_track["audit"],
    )

    if args.html is not None:
        html_text = _render_html_from_payload(payload, title=args.title)
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(html_text, encoding="utf-8")

    if args.md is not None:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text(md_text, encoding="utf-8")

    if args.html is None and args.md is None:
        sys.stdout.write(md_text)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
