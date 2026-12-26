"""Minimal report scaffold (expanded by Lane 3 into self-tested HTML/SVG leaderboard)."""

from __future__ import annotations

from typing import Sequence

from anti_slop_bench.ranking import EloEntry


def render_markdown_leaderboard(entries: Sequence[EloEntry]) -> str:
    lines = [
        "| Rank | Model | ELO | 95% CI | W / L / T | Matches |",
        "|---:|---|---:|---|---|---:|",
    ]
    for rank, e in enumerate(entries, 1):
        lines.append(
            f"| {rank} | `{e.model_id}` | {e.elo:.1f} | [{e.ci_low:.1f}, {e.ci_high:.1f}] "
            f"| {e.wins:.1f} / {e.losses:.1f} / {e.ties} | {e.matches} |"
        )
    return "\n".join(lines) + "\n"
