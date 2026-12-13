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


def _scored(case_id):
    r = load_requests("scored")
    return r[r.case_id == case_id].iloc[0]


@pytest.mark.parametrize("case_id,expect,left", [
    ("case_282", [("ad_34", "scope_471", 150)], 0),     # reservation: $9.40 signed beats $6.00 despite fewer orders
    ("case_470", [], 135),                               # both reservations project negative net -> leave it open
    ("case_296", [("ad_124", "scope_1402", 155)], 0),   # question terms $18 vs $25, effective before as_of
])
def test_signed_contribution_terms_drive_net_value(case_id, expect, left):
    _, allocs, unallocated = _run(_scored(case_id))
    assert sorted((a.ad_id, a.scope_id, a.amount) for a in allocs) == expect
    assert unallocated == left


def test_next_cycle_contribution_revision_is_not_used():
    # case_59 as_of 2026-07-24: ad-limit_738 ($11.45, effective 07-25, "not approved") must not replace $9.20.
    c = {(x.ad_id, x.scope_id): x for x in _run(_scored("case_59"))[0]}[("ad_101", "scope_340")]
    assert (c.unit_value, c.unit_value_source, c.projected_outcomes, c.projected_net) == (9.2, "ad-limit_737", 21, 46.65)
