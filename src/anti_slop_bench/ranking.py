"""Bradley-Terry MLE ELO, bootstrap 95% CIs, position-bias flip rate, and inter-judge agreement."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import math
from typing import Sequence

import numpy as np
from scipy.optimize import minimize

from anti_slop_bench.schema import PairwiseVerdict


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

    def to_dict(self) -> dict:
        return asdict(self)


def _fit_bt_strengths(
    n_models: int,
    pair_outcomes: list[tuple[int, int, float]],
    l2_reg: float = 1e-4,
) -> np.ndarray:
    """Fit log-strength parameters theta via regularized Bradley-Terry MLE (mean-centered)."""
    if n_models == 0:
        return np.array([], dtype=np.float64)
    if not pair_outcomes:
        return np.zeros(n_models, dtype=np.float64)

    def nll(theta: np.ndarray) -> float:
        loss = l2_reg * float(np.sum(theta * theta))
        for i, j, w_i in pair_outcomes:
            diff = theta[i] - theta[j]
            # Numerically stable log(1 + exp(diff))
            log_denom = math.log1p(math.exp(-abs(diff))) + max(diff, 0.0)
            loss += -(w_i * diff - log_denom)
        return loss

    def grad(theta: np.ndarray) -> np.ndarray:
        g = 2.0 * l2_reg * theta
        for i, j, w_i in pair_outcomes:
            diff = max(-40.0, min(40.0, float(theta[i] - theta[j])))
            p_i = 1.0 / (1.0 + math.exp(-diff))
            err = p_i - w_i
            g[i] += err
            g[j] -= err
        return g

    res = minimize(nll, np.zeros(n_models, dtype=np.float64), jac=grad, method="BFGS")
    theta = res.x - np.mean(res.x)
    return theta


def compute_bradley_terry_elo(
    verdicts: Sequence[PairwiseVerdict],
    *,
    base: float = 1500.0,
    scale: float = 400.0,
    bootstrap_resamples: int = 400,
    ci_level: float = 0.95,
    seed: int = 42,
) -> list[EloEntry]:
    """Compute Bradley-Terry MLE ELO ratings with nonparametric bootstrap CIs from swapped verdicts."""
    models = sorted({v.candidate_a for v in verdicts} | {v.candidate_b for v in verdicts})
    if not models:
        return []
    idx = {m: i for i, m in enumerate(models)}

    outcomes: list[tuple[int, int, float]] = []
    wins = defaultdict(float)
    losses = defaultdict(float)
    ties = defaultdict(int)
    matches = defaultdict(int)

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

    theta = _fit_bt_strengths(len(models), outcomes)
    factor = scale / math.log(10.0)
    elos = base + theta * factor

    # Bootstrap confidence intervals over paired verdicts.
    rng = np.random.default_rng(seed)
    boot_elos = np.zeros((bootstrap_resamples, len(models)), dtype=np.float64)
    n_obs = len(outcomes)
    for b in range(bootstrap_resamples):
        sample_idx = rng.integers(0, n_obs, size=n_obs)
        sample = [outcomes[k] for k in sample_idx]
        boot_theta = _fit_bt_strengths(len(models), sample)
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
