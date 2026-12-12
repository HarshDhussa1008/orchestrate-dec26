"""Real schema of the supplied dataset, and how each table is time-filtered.

Mapped from dataset/ on 2026-12-12 (repo commit 44cc3a7). Each request has an
`as_of` cutoff. Every evidence table declares which column says when a row
became known, so one function (common.data.visible) can filter all of them.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

from common.log import REPO_ROOT

DATASET_DIR = REPO_ROOT / os.environ.get("ORCH_DATASET_DIR", "dataset")
SCORED_REQUESTS = "marketing_requests.csv"
SAMPLE_REQUESTS = "sample_marketing_requests.csv"
SAMPLE_OUTPUT = "sample_output.csv"
BRIEFS_DIR = "campaign_briefs"

OUTPUT_COLUMNS = [
    "case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
    "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale",
]


@dataclass(frozen=True)
class RequestSchema:
    case_id: str = "case_id"
    campaign_id: str = "campaign_id"          # -> campaign_briefs/, ads.campaign_id
    question: str = "question"
    as_of: str = "as_of"                      # cutoff: evidence must be reported on or before this date
    decision_deadline: str = "decision_deadline"   # always 2-4 days after as_of
    budget_usd: str = "budget_usd"
    objective: str = "objective"              # cost_per_outcome | net_value | max_confirmed_outcomes
    success_event: str = "success_event"      # matches outcome_reports.event
    outcome_value_usd: str = "outcome_value_usd"     # only set for some net_value cases
    incentive_cost_usd: str = "incentive_cost_usd"   # only set for 10 cases
    secondary_metric: str = "secondary_metric"       # matches secondary_reports.metric
    secondary_operator: str = "secondary_operator"   # "<=" (490) or ">=" (10)
    secondary_limit_pct: str = "secondary_limit_pct" # percent, e.g. 10 means 10%


REQ = RequestSchema()


@dataclass(frozen=True)
class TableSpec:
    """How to load and time-filter one evidence table.

    known_col:  date the row became known. Visible iff known_col <= as_of (inclusive).
    key:        columns identifying one fact; a later version replaces an earlier one.
                None = rows are independent records, no versioning.
    value_col:  the measured value; NULL means "not yet available".
    settles_col: date a pending value is expected (only set on pending placeholders).
    effective_col: date the row takes effect (ad_limits only); may be after known_col.
    """
    db: str
    table: str
    known_col: str | None
    key: tuple[str, ...] | None = None
    value_col: str | None = None
    settles_col: str | None = None
    effective_col: str | None = None


TABLES: dict[str, TableSpec] = {
    # Static: no dates. Scopes are per case (scope_id unique to one case_id).
    "ads": TableSpec("ads.sqlite", "ads", known_col=None),
    "case_scopes": TableSpec("case_scopes.sqlite", "case_scopes", known_col=None),
    # Delivery rows have no report date; a delivery is known from its delivery date.
    # (Profiled: no delivery is dated after its case's as_of, but we still filter.)
    "delivery_report": TableSpec("delivery_report.sqlite", "delivery_report", known_col="delivery_date"),
    "outcome_reports": TableSpec(
        "outcome_reports.sqlite", "outcome_reports", known_col="reported_on",
        key=("delivery_id", "event", "stage"), value_col="count", settles_col="settles_on",
    ),
    "secondary_reports": TableSpec(
        "secondary_reports.sqlite", "secondary_reports", known_col="reported_on",
        key=("delivery_id", "metric"), value_col="numerator", settles_col="settles_on",
    ),
    "ad_limits": TableSpec(
        "ad_limits.sqlite", "ad_limits", known_col="reported_on",
        key=("scope_id", "ad_id"), value_col="max_spend_usd", effective_col="effective_on",
    ),
    # One row per (comparison, arm, delivery); all rows of a comparison share reported_on.
    "ab_tests": TableSpec("ab_tests.sqlite", "ab_tests", known_col="reported_on"),
    "video_segment_metrics": TableSpec(
        "video_segment_metrics.sqlite", "video_segment_metrics", known_col="reported_on",
    ),
}

# Outcome rows whose measurement_definition marks them as NOT the qualifying
# figure. They stay visible (the agent may cite them as the misleading number),
# but they never replace an authoritative version of the same key.
# Example: delivery_1061 signed reconciliation = 13 (Jan 28), then an
# "Operational dashboard export" = 27 (Jan 29) that includes repeat submissions.
NON_AUTHORITATIVE_PATTERNS = [
    r"^Operational dashboard export",
    r"^Dashboard placeholder",
    r"^Provisional browser-session completions",
    r"^Planning deck labels this result",
    r"^(?:Numerator|Denominator) for the old dashboard",
    r"^Session denominator for this dashboard",
]
NON_AUTHORITATIVE_RE = re.compile("|".join(NON_AUTHORITATIVE_PATTERNS))
