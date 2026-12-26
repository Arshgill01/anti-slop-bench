import json
from pathlib import Path

import pytest

from anti_slop_bench.inspect_tasks import build_inspect_samples
from anti_slop_bench.schema import compute_weighted_rubric
from anti_slop_bench.tasks_catalog import TASKS, TASKS_BY_ID, get_tasks


def test_catalog_has_15_unique_tasks():
    assert len(TASKS) == 15
    assert len(TASKS_BY_ID) == 15
    assert len(get_tasks("ui")) == 8
    assert len(get_tasks("prose")) == 7
    for t in TASKS:
        assert t.stranger_task and t.prompt and t.primary_object
        assert len(t.required_evidence) >= 3


def test_weighted_rubric_math_matches_contract():
    contract = json.loads(
        (Path(__file__).resolve().parents[1] / "contract" / "rubric_contract.json").read_text()
    )
    weights = contract["ui_rubric"]["weights"]
    assert sum(weights.values()) == 100
    assert compute_weighted_rubric(
        {"first_action": 4, "coherence": 4, "restraint": 4, "asset_fit": 4}, weights
    ) == 100.0
    assert compute_weighted_rubric(
        {"first_action": 2, "coherence": 2, "restraint": 2, "asset_fit": 2}, weights
    ) == 50.0
    assert compute_weighted_rubric({"first_action": 4, "coherence": 3}, weights) is None
    with pytest.raises(ValueError):
        compute_weighted_rubric(
            {"first_action": 5, "coherence": 4, "restraint": 4, "asset_fit": 4}, weights
        )


def test_inspect_sample_builders():
    assert len(build_inspect_samples("ui")) == 8
    assert len(build_inspect_samples("prose")) == 7
