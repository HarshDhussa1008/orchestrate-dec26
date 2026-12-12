"""Deterministic engine vs the 37 worked sample plans, and invariants on all 500 scored cases."""
import json

import pandas as pd
import pytest

from agent.allocator import allocate, check_plan
from agent.metrics import build_candidates
from common.config import DATASET_DIR
from common.data import case_evidence, load_requests

GOLD = pd.read_csv(DATASET_DIR / "sample_output.csv").set_index("case_id")


def _run(case):
    cands = build_candidates(case, case_evidence(case))
    allocs, left = allocate(cands, float(case.budget_usd), case.objective)
    return cands, allocs, left


def test_sample_allocations_match_worked_plans():
    misses = []
    for _, c in load_requests("sample").iterrows():
        _, allocs, left = _run(c)
        mine = sorted((a.ad_id, a.scope_id, a.amount) for a in allocs)
        gold = sorted((a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"])
                      for a in json.loads(GOLD.loc[c.case_id, "allocations_json"]))
        if mine != gold or abs(left - GOLD.loc[c.case_id, "unallocated_budget_usd"]) > 0.01:
            misses.append(c.case_id)
    assert misses == []


def test_sample_decision_metrics_match_worked_plans():
    bad = []
    for _, c in load_requests("sample").iterrows():
        cands = {(x.ad_id, x.scope_id): x for x in _run(c)[0]}
        for d in json.loads(GOLD.loc[c.case_id, "decision_metrics_json"]):
            x = cands.get((d["ad_variant_id"], d["scope"]["scope_id"]))
            if x is None or x.primary_value != d["primary"]["value"] or x.secondary_value != d["secondary"]["value"] \
                    or x.meets_limit != d["secondary"]["meets_limit"] or x.secondary_status != d["secondary"]["status"]:
                bad.append((c.case_id, d["ad_variant_id"], d["scope"]["scope_id"]))
    assert bad == []


@pytest.mark.parametrize("which", ["scored", "sample"])
def test_every_plan_passes_independent_check(which):
    for _, c in load_requests(which).iterrows():
        cands, allocs, left = _run(c)
        assert check_plan(allocs, left, cands, float(c.budget_usd)) == [], c.case_id
        assert left >= 0 and all(a.amount > 0 for a in allocs)
