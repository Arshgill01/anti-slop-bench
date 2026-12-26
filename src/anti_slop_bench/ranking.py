"""Bradley-Terry MLE ELO, bootstrap 95% CIs, position-bias stats, inter-judge agreement & calibration audit."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize

from anti_slop_bench.schema import PairwiseVerdict, RubricScore

DEFAULT_CONTRACT_PATH = Path(__file__).resolve().parents[2] / "contract" / "rubric_contract.json"

_CRAFT_HINTS = ("craft", "high_restraint", "editorial_minimal", "human_grade", "reference")
_SLOP_HINTS = ("slop_control", "slop")


@dataclass(frozen=True)
class EloEntry:
    model_id: str
    elo: float
    ci_low: float
    ci_high: float
    wins: float
    losses: float
    ties: int
    matches: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationAuditResult:
    passed: bool
    craft_models: list[str]
    slop_models: list[str]
    craft_elo_min: float | None
    slop_elo_max: float | None
    elo_margin: float | None
    craft_beats_slop: bool
    flip_rate: float
    max_acceptable_flip_rate: float
    flip_rate_ok: bool
    craft_rubric_mean: float | None = None
    slop_rubric_mean: float | None = None
    rubric_separation_ok: bool = True
    failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fit_bt_strengths(
    n_models: int,
    pair_outcomes: Sequence[tuple[int, int, float]] | np.ndarray,
    l2_reg: float = 1e-4,
) -> np.ndarray:
    """Fit log-strength parameters theta via L2-regularized Bradley-Terry MLE (mean-centered).

    L2 regularization guarantees a unique, finite optimum even under ties, 100%-win dominance,
    or disconnected comparison graph components.
    """
    if n_models == 0:
        return np.array([], dtype=np.float64)
    if len(pair_outcomes) == 0:
        return np.zeros(n_models, dtype=np.float64)

    # Aggregate into sufficient statistics per unordered directed pair (i, j) for fast BFGS.
    pair_wins: dict[tuple[int, int], float] = defaultdict(float)
    pair_counts: dict[tuple[int, int], float] = defaultdict(float)
    for row in pair_outcomes:
        i, j, w_i = int(row[0]), int(row[1]), float(row[2])
        if i == j:
            continue
        if i < j:
            pair_wins[(i, j)] += w_i
            pair_counts[(i, j)] += 1.0
        else:
            pair_wins[(j, i)] += 1.0 - w_i
            pair_counts[(j, i)] += 1.0

    if not pair_counts:
        return np.zeros(n_models, dtype=np.float64)

    keys = list(pair_counts.keys())
    idx_i = np.array([k[0] for k in keys], dtype=np.intp)
    idx_j = np.array([k[1] for k in keys], dtype=np.intp)
    wins_ij = np.array([pair_wins[k] for k in keys], dtype=np.float64)
    counts_ij = np.array([pair_counts[k] for k in keys], dtype=np.float64)

    def nll_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        diff = theta[idx_i] - theta[idx_j]
        # Numerically stable log(1 + exp(diff)) via np.logaddexp.
        log_denom = np.logaddexp(0.0, diff)
        loss = float(l2_reg * np.dot(theta, theta) + np.sum(counts_ij * log_denom - wins_ij * diff))

        clipped = np.clip(diff, -40.0, 40.0)
        p_i = 1.0 / (1.0 + np.exp(-clipped))
        err = counts_ij * p_i - wins_ij
        grad = 2.0 * l2_reg * theta
        grad += np.bincount(idx_i, weights=err, minlength=n_models)
        grad -= np.bincount(idx_j, weights=err, minlength=n_models)
        return loss, grad

    res = minimize(
        nll_and_grad,
        np.zeros(n_models, dtype=np.float64),
        jac=True,
        method="BFGS",
    )
    theta = res.x - float(np.mean(res.x))
    return theta


def compute_bradley_terry_elo(
    verdicts: Sequence[PairwiseVerdict],
    *,
    base: float = 1500.0,
    scale: float = 400.0,
    bootstrap_resamples: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
    l2_reg: float = 1e-4,
) -> list[EloEntry]:
    """Compute Bradley-Terry MLE ELO ratings with nonparametric bootstrap CIs from swapped verdicts."""
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}")
    if bootstrap_resamples < 0:
        raise ValueError(f"bootstrap_resamples must be >= 0, got {bootstrap_resamples}")
    if l2_reg <= 0.0:
        raise ValueError(f"l2_reg must be positive to stabilize ties/disconnected graphs, got {l2_reg}")

    models = sorted({v.candidate_a for v in verdicts} | {v.candidate_b for v in verdicts})
    if not models:
        return []
    idx = {m: i for i, m in enumerate(models)}

    outcomes: list[tuple[int, int, float]] = []
    wins: dict[str, float] = defaultdict(float)
    losses: dict[str, float] = defaultdict(float)
    ties: dict[str, int] = defaultdict(int)
    matches: dict[str, int] = defaultdict(int)

    for v in verdicts:
        i, j = idx[v.candidate_a], idx[v.candidate_b]
        w = v.resolved_winner
        matches[v.candidate_a] += 1
        matches[v.candidate_b] += 1
        if w == "A":
            outcomes.append((i, j, 1.0))
            wins[v.candidate_a] += 1.0
            losses[v.candidate_b] += 1.0
        elif w == "B":
            outcomes.append((i, j, 0.0))
            wins[v.candidate_b] += 1.0
            losses[v.candidate_a] += 1.0
        else:
            outcomes.append((i, j, 0.5))
            wins[v.candidate_a] += 0.5
            wins[v.candidate_b] += 0.5
            losses[v.candidate_a] += 0.5
            losses[v.candidate_b] += 0.5
            ties[v.candidate_a] += 1
            ties[v.candidate_b] += 1

    outcomes_arr = np.array(outcomes, dtype=np.float64)
    theta = _fit_bt_strengths(len(models), outcomes_arr, l2_reg=l2_reg)
    factor = scale / math.log(10.0)
    elos = base + theta * factor

    if bootstrap_resamples == 0 or len(outcomes) == 0:
        lows = elos.copy()
        highs = elos.copy()
    else:
        rng = np.random.default_rng(seed)
        boot_elos = np.zeros((bootstrap_resamples, len(models)), dtype=np.float64)
        n_obs = len(outcomes)
        for b in range(bootstrap_resamples):
            sample_idx = rng.integers(0, n_obs, size=n_obs)
            boot_theta = _fit_bt_strengths(len(models), outcomes_arr[sample_idx], l2_reg=l2_reg)
            boot_elos[b] = base + boot_theta * factor

        alpha = (1.0 - ci_level) / 2.0
        lows = np.quantile(boot_elos, alpha, axis=0)
        highs = np.quantile(boot_elos, 1.0 - alpha, axis=0)

    entries = [
        EloEntry(
            model_id=m,
            elo=round(float(elos[i]), 1),
            ci_low=round(float(lows[i]), 1),
            ci_high=round(float(highs[i]), 1),
            wins=round(wins[m], 1),
            losses=round(losses[m], 1),
            ties=ties[m],
            matches=matches[m],
        )
        for i, m in enumerate(models)
    ]
    entries.sort(key=lambda e: (-e.elo, e.model_id))
    return entries


def position_bias_stats(verdicts: Sequence[PairwiseVerdict]) -> dict[str, float]:
    """Measure order-swap consistency and first-slot preference across A/B vs B/A runs."""
    n = len(verdicts)
    if n == 0:
        return {"total_pairs": 0.0, "consistent_rate": 1.0, "flip_rate": 0.0, "first_slot_bias": 0.0}
    consistent = sum(1 for v in verdicts if v.consistent)
    # In AB, first slot is A; in BA, first slot is B.
    first_slot_wins = sum((1 if v.winner_ab == "A" else 0) + (1 if v.winner_ba == "B" else 0) for v in verdicts)
    decisive_calls = sum((1 if v.winner_ab != "tie" else 0) + (1 if v.winner_ba != "tie" else 0) for v in verdicts)
    first_bias = (first_slot_wins / decisive_calls - 0.5) if decisive_calls > 0 else 0.0
    return {
        "total_pairs": float(n),
        "consistent_rate": round(consistent / n, 4),
        "flip_rate": round(1.0 - (consistent / n), 4),
        "first_slot_bias": round(first_bias, 4),
    }


def cohens_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> float:
    """Compute nominal Cohen's kappa between two judges over aligned items."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Judge label sequences must have equal length")
    n = len(labels_a)
    if n == 0:
        return 1.0
    cats = sorted(set(labels_a) | set(labels_b))
    p_o = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    p_e = sum((labels_a.count(c) / n) * (labels_b.count(c) / n) for c in cats)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(1.0 - p_o) < 1e-12 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def krippendorff_alpha_nominal(
    ratings: Mapping[str, Mapping[Any, Any]] | Sequence[Sequence[Any]],
) -> float:
    """Compute nominal Krippendorff's alpha for >=2 judges with arbitrary missing ratings.

    Accepts either:
    - A sequence of coder rows ``[[label_or_None, ...], ...]`` of uniform length, or
    - A mapping ``{judge_id: {item_id: label_or_None, ...}}``.

    Units rated by fewer than 2 judges are excluded per Krippendorff (2011).
    """
    units: list[list[Any]] = []
    if isinstance(ratings, Mapping):
        if len(ratings) < 2:
            raise ValueError("krippendorff_alpha_nominal requires at least 2 judges")
        item_ids = sorted({item_id for coder_map in ratings.values() for item_id in coder_map.keys()}, key=str)
        for item_id in item_ids:
            vals = [coder_map.get(item_id) for coder_map in ratings.values() if coder_map.get(item_id) is not None]
            if len(vals) >= 2:
                units.append(vals)
    else:
        rows = list(ratings)
        if len(rows) < 2:
            raise ValueError("krippendorff_alpha_nominal requires at least 2 judges")
        n_units = len(rows[0])
        if any(len(r) != n_units for r in rows):
            raise ValueError("All judge rows in reliability matrix must have identical length")
        for u in range(n_units):
            vals = [row[u] for row in rows if row[u] is not None]
            if len(vals) >= 2:
                units.append(vals)

    total_n = sum(len(u) for u in units)
    if total_n < 2:
        raise ValueError("No pairable items rated by at least 2 judges")

    marginal: Counter[Any] = Counter()
    observed_agree_sum = 0.0
    for vals in units:
        m_u = len(vals)
        counts = Counter(vals)
        marginal.update(counts)
        same_pairs = sum(c * (c - 1) for c in counts.values())
        observed_agree_sum += same_pairs / (m_u - 1)

    d_o = 1.0 - (observed_agree_sum / total_n)
    expected_agree = sum(c * (c - 1) for c in marginal.values()) / (total_n * (total_n - 1))
    d_e = 1.0 - expected_agree

    if abs(d_e) < 1e-12:
        return 1.0 if abs(d_o) < 1e-12 else 0.0
    return round(1.0 - (d_o / d_e), 4)


def inter_judge_agreement(verdicts: Sequence[PairwiseVerdict]) -> dict[str, Any]:
    """Compute canonicalized multi-judge Krippendorff's alpha and pairwise Cohen's kappa."""
    by_judge: dict[str, dict[tuple[str, str, str], str]] = defaultdict(dict)
    for v in verdicts:
        if v.candidate_a <= v.candidate_b:
            key = (v.task_id, v.candidate_a, v.candidate_b)
            label = v.resolved_winner
        else:
            key = (v.task_id, v.candidate_b, v.candidate_a)
            w = v.resolved_winner
            label = "B" if w == "A" else ("A" if w == "B" else "tie")
        by_judge[v.judge_id][key] = label

    judges = sorted(by_judge.keys())
    if len(judges) < 2:
        return {
            "judge_ids": judges,
            "num_judges": len(judges),
            "shared_items": 0,
            "krippendorff_alpha": None,
            "mean_cohens_kappa": None,
            "pairwise_cohens_kappa": {},
        }

    all_keys = {k for m in by_judge.values() for k in m.keys()}
    shared_items = sum(1 for k in all_keys if sum(1 for j in judges if k in by_judge[j]) >= 2)

    alpha: float | None = None
    if shared_items >= 1:
        alpha = krippendorff_alpha_nominal(by_judge)

    pair_kappas: dict[str, float] = {}
    for i in range(len(judges)):
        for j in range(i + 1, len(judges)):
            j1, j2 = judges[i], judges[j]
            common = sorted(set(by_judge[j1].keys()) & set(by_judge[j2].keys()))
            if common:
                k = cohens_kappa(
                    [by_judge[j1][c] for c in common],
                    [by_judge[j2][c] for c in common],
                )
                pair_kappas[f"{j1} vs {j2}"] = k

    mean_kappa = round(sum(pair_kappas.values()) / len(pair_kappas), 4) if pair_kappas else None
    return {
        "judge_ids": judges,
        "num_judges": len(judges),
        "shared_items": shared_items,
        "krippendorff_alpha": alpha,
        "mean_cohens_kappa": mean_kappa,
        "pairwise_cohens_kappa": pair_kappas,
    }


def pairwise_win_matrix(
    verdicts: Sequence[PairwiseVerdict],
    *,
    models: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build head-to-head win-rate matrix (ties count as 0.5) from resolved swapped verdicts."""
    seen = sorted({v.candidate_a for v in verdicts} | {v.candidate_b for v in verdicts})
    if models is not None:
        ordered = list(dict.fromkeys(list(models) + [m for m in seen if m not in models]))
    else:
        ordered = seen

    wins: dict[str, dict[str, float]] = {r: {c: 0.0 for c in ordered} for r in ordered}
    ties: dict[str, dict[str, int]] = {r: {c: 0 for c in ordered} for r in ordered}
    matches: dict[str, dict[str, int]] = {r: {c: 0 for c in ordered} for r in ordered}

    for v in verdicts:
        a, b = v.candidate_a, v.candidate_b
        matches[a][b] += 1
        matches[b][a] += 1
        w = v.resolved_winner
        if w == "A":
            wins[a][b] += 1.0
        elif w == "B":
            wins[b][a] += 1.0
        else:
            wins[a][b] += 0.5
            wins[b][a] += 0.5
            ties[a][b] += 1
            ties[b][a] += 1

    win_rate: dict[str, dict[str, float | None]] = {}
    for r in ordered:
        win_rate[r] = {}
        for c in ordered:
            if r == c or matches[r][c] == 0:
                win_rate[r][c] = None
            else:
                win_rate[r][c] = round(wins[r][c] / matches[r][c], 4)

    return {
        "models": ordered,
        "win_rate": win_rate,
        "wins": wins,
        "ties": ties,
        "matches": matches,
    }


def _load_max_flip_rate(contract_path: Path | None = None) -> float:
    path = contract_path or DEFAULT_CONTRACT_PATH
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        val = data.get("pairwise_protocol", {}).get("max_acceptable_position_flip_rate")
        if val is not None:
            return float(val)
    return 0.25


def _infer_calibration_groups(
    model_ids: Sequence[str],
    *,
    craft_ids: Sequence[str] | None = None,
    slop_ids: Sequence[str] | None = None,
    profile_map: Mapping[str, str] | None = None,
) -> tuple[list[str], list[str]]:
    if craft_ids is not None:
        crafts = [m for m in model_ids if m in set(craft_ids)]
    else:
        crafts = []
        for m in model_ids:
            label = (profile_map.get(m, "") if profile_map else m).lower()
            if any(h in label for h in _CRAFT_HINTS) and not any(s in label for s in _SLOP_HINTS):
                crafts.append(m)

    if slop_ids is not None:
        slops = [m for m in model_ids if m in set(slop_ids)]
    else:
        slops = []
        for m in model_ids:
            label = (profile_map.get(m, "") if profile_map else m).lower()
            if any(s in label for s in _SLOP_HINTS):
                slops.append(m)

    return crafts, slops


def calibration_audit(
    verdicts: Sequence[PairwiseVerdict],
    *,
    entries: Sequence[EloEntry] | None = None,
    rubric_scores: Sequence[RubricScore] | None = None,
    craft_ids: Sequence[str] | None = None,
    slop_ids: Sequence[str] | None = None,
    profile_map: Mapping[str, str] | None = None,
    contract_path: Path | None = None,
    max_flip_rate: float | None = None,
    bootstrap_resamples: int = 200,
    seed: int = 42,
) -> CalibrationAuditResult:
    """Verify calibration controls: craft > slop_control and flip_rate <= contract ceiling."""
    elo_entries = (
        list(entries)
        if entries is not None
        else compute_bradley_terry_elo(verdicts, bootstrap_resamples=bootstrap_resamples, seed=seed)
    )
    elo_by_model = {e.model_id: e.elo for e in elo_entries}
    model_ids = [e.model_id for e in elo_entries]

    crafts, slops = _infer_calibration_groups(
        model_ids,
        craft_ids=craft_ids,
        slop_ids=slop_ids,
        profile_map=profile_map,
    )

    bias = position_bias_stats(verdicts)
    flip_rate = float(bias["flip_rate"])
    threshold = float(max_flip_rate) if max_flip_rate is not None else _load_max_flip_rate(contract_path)
    flip_rate_ok = flip_rate <= threshold

    failures: list[str] = []
    if not crafts:
        failures.append("No craft calibration model found in ELO entries")
    if not slops:
        failures.append("No slop_control calibration model found in ELO entries")

    craft_elo_min: float | None = min((elo_by_model[m] for m in crafts), default=None)
    slop_elo_max: float | None = max((elo_by_model[m] for m in slops), default=None)
    elo_margin: float | None = (
        round(craft_elo_min - slop_elo_max, 1)
        if (craft_elo_min is not None and slop_elo_max is not None)
        else None
    )
    craft_beats_slop = bool(elo_margin is not None and elo_margin > 0.0)
    if crafts and slops and not craft_beats_slop:
        failures.append(
            f"Calibration inversion: min craft ELO ({craft_elo_min}) <= max slop_control ELO ({slop_elo_max})"
        )

    if not flip_rate_ok:
        failures.append(
            f"Position-bias flip_rate {flip_rate:.4f} exceeds contract limit {threshold:.4f}"
        )

    craft_rubric_mean: float | None = None
    slop_rubric_mean: float | None = None
    rubric_sep_ok = True
    if rubric_scores:
        craft_set = set(crafts)
        slop_set = set(slops)
        craft_vals = [
            s.weighted_total for s in rubric_scores if s.candidate_id in craft_set and s.weighted_total is not None
        ]
        slop_vals = [
            s.weighted_total for s in rubric_scores if s.candidate_id in slop_set and s.weighted_total is not None
        ]
        if craft_vals and slop_vals:
            craft_rubric_mean = round(sum(craft_vals) / len(craft_vals), 2)
            slop_rubric_mean = round(sum(slop_vals) / len(slop_vals), 2)
            if craft_rubric_mean <= slop_rubric_mean:
                rubric_sep_ok = False
                failures.append(
                    f"Rubric calibration failure: craft mean ({craft_rubric_mean}) <= slop mean ({slop_rubric_mean})"
                )

    passed = craft_beats_slop and flip_rate_ok and rubric_sep_ok and len(failures) == 0
    return CalibrationAuditResult(
        passed=passed,
        craft_models=crafts,
        slop_models=slops,
        craft_elo_min=craft_elo_min,
        slop_elo_max=slop_elo_max,
        elo_margin=elo_margin,
        craft_beats_slop=craft_beats_slop,
        flip_rate=flip_rate,
        max_acceptable_flip_rate=threshold,
        flip_rate_ok=flip_rate_ok,
        craft_rubric_mean=craft_rubric_mean,
        slop_rubric_mean=slop_rubric_mean,
        rubric_separation_ok=rubric_sep_ok,
        failures=failures,
    )
