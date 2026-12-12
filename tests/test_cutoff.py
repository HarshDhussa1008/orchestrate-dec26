"""Cutoff-rule tests: synthetic cases for each rule, plus regressions pinned to real rows."""
import pandas as pd
import pytest

from common.config import TABLES
from common.data import (assert_no_leak, case_evidence, current_versions, limits_in_force,
                         load_requests, load_table, visible)

O = TABLES["outcome_reports"]
D = pd.Timestamp


def _outcomes(rows):
    df = pd.DataFrame(rows, columns=["delivery_id", "event", "stage", "count", "reported_on",
                                     "settles_on", "measurement_definition"])
    for c in ("reported_on", "settles_on"):
        df[c] = pd.to_datetime(df[c])
    df["authoritative"] = ~df.measurement_definition.fillna("").str.startswith("Operational dashboard")
    return df


# ---- synthetic ----

def test_r1_inclusive_cutoff_and_future_hidden():
    df = _outcomes([("d1", "e", "outcome", 5, "2026-01-10", None, None),
                    ("d2", "e", "outcome", 7, "2026-01-11", None, None)])
    assert set(visible(df, O, "2026-01-10").delivery_id) == {"d1"}


def test_r2_restatement_uses_version_known_at_cutoff():
    df = _outcomes([("d1", "e", "outcome", 140, "2026-08-20", None, None),
                    ("d1", "e", "outcome", 70, "2026-08-28", None, "Signed review replacing ...")])
    assert current_versions(df, O, "2026-08-27")["count"].tolist() == [140]
    assert current_versions(df, O, "2026-08-28")["count"].tolist() == [70]


def test_r3_dashboard_never_replaces_signed_figure():
    df = _outcomes([("d1", "e", "outcome", 13, "2026-01-28", None, "Signed seven-day reconciliation."),
                    ("d1", "e", "outcome", 27, "2026-01-29", None, "Operational dashboard export.")])
    cur = current_versions(df, O, "2026-01-29")
    assert cur["count"].tolist() == [13] and cur["authoritative"].all()


def test_r3_dashboard_only_key_is_kept_but_flagged():
    df = _outcomes([("d1", "e", "outcome", 27, "2026-01-29", None, "Operational dashboard export.")])
    cur = current_versions(df, O, "2026-01-29")
    assert len(cur) == 1 and not cur["authoritative"].iloc[0]


def test_r4_pending_placeholder_is_none_not_zero_or_future():
    df = _outcomes([("d1", "e", "outcome", None, "2026-03-21", "2026-03-23", "Qualification review still open"),
                    ("d1", "e", "outcome", 20, "2026-03-24", None, "Final unique qualifying outcomes")])
    pend = current_versions(df, O, "2026-03-22").iloc[0]
    assert pend.status == "pending" and pd.isna(pend["count"]) and not pend.pending_overdue
    late = current_versions(df, O, "2026-03-23").iloc[0]   # settles today, final not yet reported
    assert late.status == "pending" and late.pending_overdue
    assert current_versions(df, O, "2026-03-24").iloc[0].status == "confirmed"


def test_r5_limit_effective_later_is_upcoming_not_in_force():
    lim = pd.DataFrame({
        "limit_id": ["a", "b", "c"], "scope_id": ["s"] * 3, "ad_id": ["ad"] * 3,
        "max_spend_usd": [125.0, 0.0, 125.0],
        "effective_on": pd.to_datetime(["2026-12-11", "2026-12-16", "2026-12-21"]),
        "reported_on": pd.to_datetime(["2026-12-11", "2026-12-16", "2026-12-17"]),
    })
    now, nxt = limits_in_force(lim, "2026-12-17")
    assert now.max_spend_usd.tolist() == [0.0] and nxt.limit_id.tolist() == ["c"]
    now, nxt = limits_in_force(lim, "2026-12-15")
    assert now.max_spend_usd.tolist() == [125.0] and nxt.empty   # "b" not yet reported


def test_assert_no_leak_raises():
    df = _outcomes([("d1", "e", "outcome", 5, "2026-01-11", None, None)])
    with pytest.raises(AssertionError):
        assert_no_leak(df, O, "2026-01-10")


# ---- real data regressions ----

def test_real_delivery_1061_dashboard_trap():
    o = load_table("outcome_reports")
    o = o[(o.delivery_id == "delivery_1061") & (o.event == "confirmed_eligible_kit_request")]
    cur = current_versions(o, O, "2026-01-29")
    assert cur["count"].tolist() == [13]


def test_real_delivery_820_pending_then_final():
    o = load_table("outcome_reports")
    o = o[(o.delivery_id == "delivery_820") & (o.stage == "outcome")]
    assert current_versions(o, O, "2026-03-22").iloc[0].status == "pending"
    assert current_versions(o, O, "2026-03-24")["count"].tolist() == [20]


def test_real_case_01_sees_on_day_pending_report():
    # Sample plan cites secondary-report_04 (reported on as_of 2026-06-05) as pending.
    case = load_requests("sample").set_index("case_id").loc["case_01"]
    case["case_id"] = "case_01"
    ev = case_evidence(case)
    row = ev["secondary"].set_index("report_id").loc["secondary-report_04"]
    assert row.status == "pending" and pd.isna(row.numerator)


@pytest.mark.parametrize("which", ["scored", "sample"])
def test_every_case_bundle_is_leak_free(which):
    # case_evidence runs assert_no_leak internally; this exercises all 537 cases.
    reqs = load_requests(which)
    for _, case in reqs.iterrows():
        ev = case_evidence(case)
        assert not ev["scopes"].empty, case.case_id
