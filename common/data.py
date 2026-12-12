"""Data loading and the cutoff-date rules.

Rules, each checked against the real data (see log.txt, turn 2):

R1  Visibility. A row is usable for a request iff its "known" date is on or
    before the request's as_of (inclusive: sample plans cite 78 reports dated
    exactly on as_of and none after). Known date = reported_on, or
    delivery_date for delivery_report, which has no report date.
R2  Versions. Outcome and secondary reports can be restated (e.g. 140 -> 70
    in a "signed review replacing the cumulative snapshot"). Per key, the
    latest visible version wins...
R3  ...except non-authoritative rows (dashboard exports, placeholders,
    planning-deck labels). These never replace an authoritative version,
    even when newer. They stay visible and flagged so the agent can cite
    them as the number NOT to trust.
R4  Pending. A version with a NULL value and a settles_on date is a
    placeholder: the figure is expected on settles_on. If it is the current
    version at as_of, status is "pending" and the value is None (never 0,
    never an older or a later number).
R5  Limits. ad_limits rows have reported_on (known) and effective_on (in
    force); effective_on can be later than reported_on. The limit in force at
    as_of is the latest effective_on <= as_of among rows known by as_of.
    Limits known but not yet effective are returned separately as upcoming.
    (Profiled: every such future limit takes effect after decision_deadline.)
"""
from __future__ import annotations

import sqlite3
from functools import lru_cache

import pandas as pd

from common.config import (BRIEFS_DIR, DATASET_DIR, NON_AUTHORITATIVE_RE, REQ, SAMPLE_REQUESTS,
                           SCORED_REQUESTS, TABLES, TableSpec)
from common.log import get_logger

log = get_logger("data")
DATE_FMT = "%Y-%m-%d"


# ---------- loading ----------

def _parse_dates(df: pd.DataFrame, cols: list[str], *, source: str, required: list[str]) -> pd.DataFrame:
    """Parse ISO dates. Rows whose *required* date fails to parse are dropped and logged:
    an unknown report date cannot be proven to be before the cutoff."""
    df = df.copy()
    for c in cols:
        raw = df[c]
        df[c] = pd.to_datetime(raw, format=DATE_FMT, errors="coerce")
        bad = df[c].isna() & raw.notna()
        if bad.any():
            log.warning("%s.%s: %d values did not parse as %s", source, c, int(bad.sum()), DATE_FMT)
    missing = df[required].isna().any(axis=1) if required else pd.Series(False, index=df.index)
    if missing.any():
        log.warning("%s: dropping %d rows with no usable %s", source, int(missing.sum()), required)
        df = df[~missing]
    return df


def load_requests(which: str = "scored") -> pd.DataFrame:
    fname = {"scored": SCORED_REQUESTS, "sample": SAMPLE_REQUESTS}[which]
    df = pd.read_csv(DATASET_DIR / fname)
    df = _parse_dates(df, [REQ.as_of, REQ.decision_deadline], source=fname,
                      required=[REQ.as_of, REQ.decision_deadline])
    log.info("Loaded %s: %d requests, %d campaigns", fname, len(df), df[REQ.campaign_id].nunique())
    return df.reset_index(drop=True)


def date_cols(spec: TableSpec) -> list[str]:
    return [c for c in (spec.known_col, spec.settles_col, spec.effective_col) if c]


@lru_cache(maxsize=None)
def _load_table_cached(name: str) -> pd.DataFrame:
    spec = TABLES[name]
    path = DATASET_DIR / spec.db
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as con:
        df = pd.read_sql(f'SELECT * FROM "{spec.table}"', con)
    req = [c for c in (spec.known_col, spec.effective_col) if c]
    df = _parse_dates(df, date_cols(spec), source=name, required=req)
    if name == "outcome_reports":
        df["authoritative"] = ~df["measurement_definition"].fillna("").str.contains(NON_AUTHORITATIVE_RE)
    log.info("Loaded %s: %d rows", name, len(df))
    return df


def load_table(name: str) -> pd.DataFrame:
    """Full table (all dates). Callers get a copy, so the cache can't be mutated."""
    return _load_table_cached(name).copy()


def load_brief(campaign_id: str) -> str:
    """Campaign briefs are named by brand slug, not campaign_id, so match on the file's content."""
    for p in sorted((DATASET_DIR / BRIEFS_DIR).glob("*.md")):
        text = p.read_text(encoding="utf-8")
        if f"`{campaign_id}`" in text:
            return text
    raise KeyError(f"No brief mentions {campaign_id}")


# ---------- cutoff rules ----------

def _ts(as_of) -> pd.Timestamp:
    return pd.Timestamp(as_of).normalize()


def visible(df: pd.DataFrame, spec: TableSpec, as_of) -> pd.DataFrame:
    """R1: rows known on or before as_of. Tables with no date column are returned as-is."""
    if spec.known_col is None:
        return df
    return df[df[spec.known_col] <= _ts(as_of)]


def current_versions(df: pd.DataFrame, spec: TableSpec, as_of) -> pd.DataFrame:
    """R1-R4: one current row per key as of `as_of`, with a `status` column.

    status: confirmed | pending (NULL value awaiting settles_on).
    `pending_overdue` is True when settles_on has passed but no settled
    version had been reported by as_of: still pending, and the rationale should say so.
    Keys whose only visible rows are non-authoritative are kept, with authoritative=False.
    """
    v = visible(df, spec, as_of)
    if spec.key is None:
        return v.reset_index(drop=True)
    v = v.copy()
    if "authoritative" not in v.columns:
        v["authoritative"] = True
    # Sort so that, per key, the last row is: authoritative first, then newest report,
    # then later file order (a stable tie-break for same-day versions).
    v["_ord"] = range(len(v))
    v = v.sort_values(["authoritative", spec.known_col, "_ord"], kind="stable")
    cur = v.drop_duplicates(subset=list(spec.key), keep="last").drop(columns="_ord")
    if spec.value_col:
        null = cur[spec.value_col].isna()
        cur["status"] = null.map({True: "pending", False: "confirmed"})
        if spec.settles_col:
            cur["pending_overdue"] = null & (cur[spec.settles_col] <= _ts(as_of))
    return cur.sort_index().reset_index(drop=True)


def limits_in_force(df: pd.DataFrame, as_of) -> tuple[pd.DataFrame, pd.DataFrame]:
    """R5: (in_force, upcoming) ad limits at as_of."""
    spec = TABLES["ad_limits"]
    v = visible(df, spec, as_of)
    now = v[v[spec.effective_col] <= _ts(as_of)]
    upcoming = v[v[spec.effective_col] > _ts(as_of)]
    now = (now.assign(_ord=range(len(now)))
              .sort_values([spec.effective_col, spec.known_col, "_ord"], kind="stable")
              .drop_duplicates(subset=list(spec.key), keep="last").drop(columns="_ord"))
    return now.reset_index(drop=True), upcoming.reset_index(drop=True)


def assert_no_leak(df: pd.DataFrame, spec: TableSpec, as_of) -> None:
    """Hard check on anything the agent is about to use. Raises on any row known after as_of."""
    if spec.known_col is None or df.empty:
        return
    late = df[spec.known_col] > _ts(as_of)
    if late.any():
        raise AssertionError(
            f"{spec.table}: {int(late.sum())} rows known after as_of {_ts(as_of).date()} "
            f"(latest {df.loc[late, spec.known_col].max().date()})"
        )


# ---------- per-case evidence bundle ----------

def case_evidence(case: pd.Series) -> dict[str, pd.DataFrame]:
    """Everything the agent may see for one request, already cut to as_of.

    Join path (from problem_statement.md): case_id -> case_scopes.scope_id ->
    delivery_report.delivery_id -> outcome/secondary/video/ab_tests; ads via ad_id.
    """
    as_of = case[REQ.as_of]
    scopes = load_table("case_scopes")
    scopes = scopes[scopes["case_id"] == case[REQ.case_id]]

    all_scopes = load_table("case_scopes")
    all_dr = load_table("delivery_report")
    dr = visible(all_dr[all_dr["scope_id"].isin(scopes["scope_id"])], TABLES["delivery_report"], as_of)

    # Peer benchmarks: competitor placements carry no case_id. Keep the deliveries there whose
    # ad is a peer ad of this campaign. They are evidence only and are never funding candidates.
    ads_all = load_table("ads")
    peer_ads = set(ads_all.loc[(ads_all["campaign_id"] == case[REQ.campaign_id]) & (ads_all["ad_source"] == "peer"), "ad_id"])
    peer_scopes = all_scopes[all_scopes["case_id"].isna()]
    peer_dr = visible(all_dr[all_dr["scope_id"].isin(peer_scopes["scope_id"]) & all_dr["ad_id"].isin(peer_ads)],
                      TABLES["delivery_report"], as_of)
    peer_scopes = peer_scopes[peer_scopes["scope_id"].isin(peer_dr["scope_id"])]
    dids = set(dr["delivery_id"]) | set(peer_dr["delivery_id"])

    def by_delivery(name: str, versioned: bool) -> pd.DataFrame:
        t = load_table(name)
        t = t[t["delivery_id"].isin(dids)]
        return current_versions(t, TABLES[name], as_of) if versioned else visible(t, TABLES[name], as_of)

    lim = load_table("ad_limits")
    lim_now, lim_next = limits_in_force(lim[lim["scope_id"].isin(scopes["scope_id"])], as_of)

    ads = ads_all[(ads_all["campaign_id"] == case[REQ.campaign_id]) | ads_all["ad_id"].isin(dr["ad_id"])]

    out = {
        "scopes": scopes.reset_index(drop=True),
        "deliveries": dr.reset_index(drop=True),
        "peer_scopes": peer_scopes.reset_index(drop=True),
        "peer_deliveries": peer_dr.reset_index(drop=True),
        "outcomes": by_delivery("outcome_reports", versioned=True),
        "outcomes_all_visible": by_delivery("outcome_reports", versioned=False),  # for restatement notes
        "secondary": by_delivery("secondary_reports", versioned=True),
        "video_segments": by_delivery("video_segment_metrics", versioned=False),
        "ab_tests": by_delivery("ab_tests", versioned=False),
        "limits": lim_now,
        "limits_upcoming": lim_next,
        "ads": ads.reset_index(drop=True),
    }
    for name, tbl in [("outcomes_all_visible", "outcome_reports"), ("secondary", "secondary_reports"),
                      ("deliveries", "delivery_report"), ("peer_deliveries", "delivery_report"), ("ab_tests", "ab_tests"),
                      ("video_segments", "video_segment_metrics"), ("limits", "ad_limits")]:
        assert_no_leak(out[name], TABLES[tbl], as_of)
    return out
