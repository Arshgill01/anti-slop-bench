from anti_slop_bench.ranking import cohens_kappa, compute_bradley_terry_elo, position_bias_stats
from anti_slop_bench.report import render_markdown_leaderboard
from anti_slop_bench.schema import PairwiseVerdict


def test_bradley_terry_elo_ordering_and_position_bias():
    verdicts = [
        PairwiseVerdict("t1", "j1", "craft", "mid", "A", "A"),
        PairwiseVerdict("t2", "j1", "craft", "slop", "A", "A"),
        PairwiseVerdict("t3", "j1", "mid", "slop", "A", "A"),
        PairwiseVerdict("t4", "j1", "craft", "mid", "A", "A"),
        PairwiseVerdict("t5", "j1", "craft", "slop", "A", "A"),
        PairwiseVerdict("t6", "j1", "mid", "slop", "A", "A"),
        # Deliberate order-flip (inconsistent -> resolves to tie)
        PairwiseVerdict("t7", "j1", "mid", "craft", "A", "B"),
    ]
    entries = compute_bradley_terry_elo(verdicts, bootstrap_resamples=100, seed=1)
    assert [e.model_id for e in entries] == ["craft", "mid", "slop"]
    assert entries[0].elo > entries[1].elo > entries[2].elo
    assert entries[0].ci_low <= entries[0].elo <= entries[0].ci_high

    bias = position_bias_stats(verdicts)
    assert bias["total_pairs"] == 7.0
    assert bias["flip_rate"] > 0.0

    md = render_markdown_leaderboard(entries)
    assert "`craft`" in md and "`slop`" in md


def test_cohens_kappa_bounds():
    assert cohens_kappa(["A", "B", "A", "tie"], ["A", "B", "A", "tie"]) == 1.0
    assert cohens_kappa(["A", "B", "A", "B"], ["B", "A", "B", "A"]) < 0.0
