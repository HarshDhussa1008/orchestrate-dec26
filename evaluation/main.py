"""Independent evaluator for output.csv plus the agent's traces.

  python3 code/evaluation/main.py --run code/runs/final-500           # scored run -> evaluation/evaluation.md
  python3 code/evaluation/main.py --output dataset/sample_output.csv \\
          --which sample --no-traces --report /tmp/sample_eval.md      # sanity check on the worked plans

Independence: this file re-reads the raw SQLite tables and re-implements the
cutoff, versioning, metric and cap logic itself. It does NOT import agent.metrics,
agent.allocator or common.data, so a bug in the agent's logic cannot pass its own
check. (It imports agent.plan.extract_asks only to judge whether the agent answered
the asks that it itself identified.)

Verdicts per case:
  FAIL  any hard check fails (cutoff leak, foreign evidence, cap/limit/budget/eligibility
        violation, secondary limit not confirmed for a funded ad, wrong metric, pending shown as a number,
        a funded pair ranked below an unfunded better one, a reservation booked wrongly)
  WARN  only soft findings (fallback narrative, unanswered asks, numbers in the rationale not
        traceable to evidence, unused fundable capacity, overlong rationale)
  PASS  nothing found
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

CODE = Path(__file__).resolve().parent.parent
REPO = CODE.parent
sys.path.insert(0, str(CODE))
from agent.plan import extract_asks  # noqa: E402

DATA = REPO / "dataset"
COLUMNS = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
           "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]
# Independent heuristic for "not the qualifying figure" (keyword based, unlike the agent's prefix list).
NON_QUALIFYING = re.compile(r"dashboard|placeholder|planning deck|provisional", re.I)
TOL = 0.011


# ---------------- raw data ----------------

def _sql(db: str, table: str) -> pd.DataFrame:
    with sqlite3.connect(f"file:{DATA / db}?mode=ro", uri=True) as con:
        return pd.read_sql(f'SELECT * FROM "{table}"', con)


class Raw:
    def __init__(self):
        self.scopes = _sql("case_scopes.sqlite", "case_scopes")
        self.deliv = _sql("delivery_report.sqlite", "delivery_report")
        self.out = _sql("outcome_reports.sqlite", "outcome_reports")
        self.sec = _sql("secondary_reports.sqlite", "secondary_reports")
        self.lim = _sql("ad_limits.sqlite", "ad_limits")
        self.ab = _sql("ab_tests.sqlite", "ab_tests")
        self.seg = _sql("video_segment_metrics.sqlite", "video_segment_metrics")
        self.ads = _sql("ads.sqlite", "ads")
        self.out["_row"] = range(len(self.out))
        self.sec["_row"] = range(len(self.sec))
        # known-on date for every citable source id
        self.known = {}
        for df, idc, dc in [(self.out, "report_id", "reported_on"), (self.sec, "report_id", "reported_on"),
                            (self.lim, "limit_id", "reported_on"), (self.seg, "segment_report_id", "reported_on"),
                            (self.ab, "comparison_id", "reported_on"), (self.deliv, "delivery_id", "delivery_date")]:
            self.known.update(dict(zip(df[idc], df[dc])))
        self.src_delivery = {**dict(zip(self.out.report_id, self.out.delivery_id)),
                             **dict(zip(self.sec.report_id, self.sec.delivery_id)),
                             **dict(zip(self.seg.segment_report_id, self.seg.delivery_id))}


def _latest(df: pd.DataFrame, key: list[str]) -> pd.DataFrame:
    """Latest version per key, qualifying rows preferred over non-qualifying ones."""
    df = df.assign(_q=~df["measurement_definition"].fillna("").str.contains(NON_QUALIFYING)) \
        if "measurement_definition" in df else df.assign(_q=True)
    return df.sort_values(["_q", "reported_on", "_row"]).drop_duplicates(key, keep="last")


class CaseTruth:
    """Everything recomputed independently for one request."""

    def __init__(self, raw: Raw, req: pd.Series):
        self.req, a = req, req.as_of
        self.scopes = raw.scopes[raw.scopes.case_id == req.case_id].set_index("scope_id")
        self.deliv = raw.deliv[raw.deliv.scope_id.isin(self.scopes.index) & (raw.deliv.delivery_date <= a)]
        dids = set(self.deliv.delivery_id)
        self.dids = dids
        o = raw.out[raw.out.delivery_id.isin(dids) & (raw.out.reported_on <= a)]
        self.out = _latest(o, ["delivery_id", "event", "stage"])
        s = raw.sec[raw.sec.delivery_id.isin(dids) & (raw.sec.reported_on <= a)]
        self.sec = _latest(s, ["delivery_id", "metric"])
        lim = raw.lim[raw.lim.scope_id.isin(self.scopes.index) & (raw.lim.reported_on <= a) & (raw.lim.effective_on <= a)]
        lim = lim.assign(_r=range(len(lim))).sort_values(["effective_on", "reported_on", "_r"])
        self.lim = lim.drop_duplicates(["scope_id", "ad_id"], keep="last").set_index(["scope_id", "ad_id"])
        self.ab = raw.ab[raw.ab.delivery_id.isin(dids) & (raw.ab.reported_on <= a)]
        # Peer benchmark deliveries: shared scopes (no case_id) running a peer ad of this campaign.
        peer_ads = set(raw.ads[(raw.ads.campaign_id == req.campaign_id) & (raw.ads.ad_source == "peer")].ad_id)
        shared = set(raw.scopes[raw.scopes.case_id.isna()].scope_id)
        self.peer_dids = set(raw.deliv[raw.deliv.scope_id.isin(shared) & raw.deliv.ad_id.isin(peer_ads)
                                       & (raw.deliv.delivery_date <= a)].delivery_id)
        ads = raw.ads
        self.client_ads = set(ads[(ads.campaign_id == req.campaign_id) & (ads.ad_source == "campaign")].ad_id)
        self.case_ads = set(ads[ads.campaign_id == req.campaign_id].ad_id) | set(self.deliv.ad_id)
        self.pairs = {k: self.metrics(list(g.delivery_id)) for k, g in self.deliv.groupby(["ad_id", "scope_id"])}
        if req.objective == "net_value" and pd.isna(req.outcome_value_usd):
            for (ad, sid), m in self.pairs.items():
                self._signed(ad, sid, m)

    def _signed(self, ad: str, sid: str, m: dict) -> None:
        """Signed per-ad contribution when the request row has no outcome value. Read either from the
        ad limit in force ("Signed account finance terms for this full $P booking. Contribution is $V
        ...": a full-budget reservation) or from the question's dated terms if effective by as_of."""
        req, v, price = self.req, None, None
        if (sid, ad) in self.lim.index:
            reason = str(self.lim.loc[(sid, ad)].reason or "")
            if reason.startswith("Signed account finance terms"):
                pm = re.search(r"full \$([\d,.]+) booking", reason)
                vm = re.search(r"Contribution is \$([\d.]+)", reason)
                if pm and vm:
                    price, v = float(pm.group(1).rstrip(".").replace(",", "")), float(vm.group(1))
        if v is None:
            q = str(req.question)
            dm = re.search(r"published and effective on (\d{4}-\d{2}-\d{2})", q)
            if dm and dm.group(1) <= req.as_of:
                am = re.search(r"\$([\d.]+)(?: per qualifying unit)? for " + re.escape(ad) + r"\b", q)
                if am:
                    v = float(am.group(1))
        if v is None or m["outcomes"] is None:
            return
        inc = req.incentive_cost_usd if pd.notna(req.incentive_cost_usd) else 0.0
        m["unit_value"], m["price"] = v, price
        m["p_value"] = round(m["outcomes"] * (v - inc) - m["spend"], 2)
        if price is not None and m["spend"]:
            m["proj_outcomes"] = math.floor(price * m["outcomes"] / m["spend"] + 1e-9)
            m["proj_net"] = round(m["proj_outcomes"] * (v - inc) - price, 2)

    def metrics(self, dids: list[str]) -> dict:
        r, req = self.req, self.req
        d = self.deliv[self.deliv.delivery_id.isin(dids)]
        m = {"spend": float(d.spend_usd.sum()), "outcomes": None, "p_status": "unavailable", "p_value": None,
             "s_num": None, "s_den": None, "s_value": None, "s_status": "unavailable", "meets": None}
        o = self.out[(self.out.event == r.success_event) & (self.out.stage == "outcome")
                     & self.out.delivery_id.isin(dids) & self.out._q]
        if len(o):
            if o["count"].isna().any():
                m["p_status"] = "pending"
            else:
                m["p_status"], m["outcomes"] = "confirmed", float(o["count"].sum())
                if req.objective == "net_value":
                    if pd.notna(req.outcome_value_usd):
                        inc = req.incentive_cost_usd if pd.notna(req.incentive_cost_usd) else 0.0
                        m["p_value"] = round(m["outcomes"] * (req.outcome_value_usd - inc) - m["spend"], 2)
                elif req.objective == "max_confirmed_outcomes":
                    m["p_value"] = m["outcomes"]
                elif m["outcomes"]:
                    m["p_value"] = round(m["spend"] / m["outcomes"], 2)
        s = self.sec[(self.sec.metric == r.secondary_metric) & self.sec.delivery_id.isin(dids)]
        if len(s):
            if s.numerator.isna().any():
                m["s_status"] = "pending"
            elif s.denominator.sum() > 0:
                m["s_num"], m["s_den"] = float(s.numerator.sum()), float(s.denominator.sum())
                m["s_status"], m["s_value"] = "confirmed", round(100 * m["s_num"] / m["s_den"], 2)
                lim = float(r.secondary_limit_pct)
                m["meets"] = m["s_value"] <= lim + 1e-9 if r.secondary_operator == "<=" else m["s_value"] >= lim - 1e-9
        return m

    def cap(self, ad: str, sid: str) -> float:
        caps = []
        sc = self.scopes.loc[sid, "max_spend_usd"]
        if pd.notna(sc):
            caps.append(float(sc))
        if (sid, ad) in self.lim.index:
            L = self.lim.loc[(sid, ad)]
            caps.append(float(L.max_spend_usd))
            m = self.pairs.get((ad, sid))
            if pd.notna(L.remaining_capacity) and m and m["outcomes"]:
                caps.append(float(L.remaining_capacity) * m["spend"] / m["outcomes"])
        return min(caps) if caps else math.inf

    def fundable(self, ad: str, sid: str) -> bool:
        m = self.pairs.get((ad, sid))
        return bool(m and ad in self.client_ads and self.scopes.loc[sid, "eligible"] == 1
                    and m["p_status"] == "confirmed" and (m["outcomes"] or 0) > 0 and m["meets"] is True
                    and (m.get("proj_net") is None or m["proj_net"] > 0))

    def rank(self, ad: str, sid: str) -> float:
        m = self.pairs[(ad, sid)]
        if self.req.objective == "net_value":
            if m.get("proj_net") is not None:
                return -m["proj_net"] / m["price"]
            return -(m["p_value"] or 0) / m["spend"]
        return m["spend"] / m["outcomes"]


# ---------------- checks ----------------

def _nums(text: str) -> list[float]:
    t = re.sub(r"\b(?:case|campaign|scope|delivery|ad|ad-limit|outcome-report|secondary-report|ab-test|arm|"
               r"video-segment)_\d+\b", " ", text)
    t = re.sub(r"[\w./-]+\.(?:jpe?g|png|gif|webp|mp4|mov|pdf|csv|json)\b", " ", t, flags=re.I)  # file names
    t = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", t)                   # ISO dates
    t = re.sub(r"\b\d{1,2}:\d{2}\b", " ", t)                        # timestamps
    return [float(x.replace(",", "")) for x in re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", t)]


def _grounded_set(truth: CaseTruth, row: dict) -> set[float]:
    req = truth.req
    vals = {float(req.budget_usd), float(req.secondary_limit_pct), float(row["unallocated_budget_usd"]),
            0.0, 1.0, 2.0, 100.0}
    for x in ("outcome_value_usd", "incentive_cost_usd"):
        if pd.notna(req[x]):
            vals.add(float(req[x]))
    vals |= {float(a["allocation_usd"]) for a in row["allocations_json"]}
    vals.add(float(sum(a["allocation_usd"] for a in row["allocations_json"])))
    lim = float(req.secondary_limit_pct)
    for (ad, sid), m in truth.pairs.items():
        for k in ("spend", "outcomes", "p_value", "s_num", "s_den", "s_value"):
            if m[k] is not None:
                vals.add(float(m[k]))
        if m["outcomes"] and m["spend"]:
            vals |= {round(100 * m["outcomes"] / m["spend"], 2), round(m["spend"] / m["outcomes"], 2)}
            if m["p_value"] is not None and req.objective == "net_value":
                vals.add(round(m["p_value"] / m["spend"], 2))
        if m["s_value"] is not None:
            vals |= {round(abs(lim - m["s_value"]), 2), round(100 * (m["s_num"] + 1) / m["s_den"], 2)}
            if m["s_num"] >= 1:
                vals.add(round(100 * (m["s_num"] - 1) / m["s_den"], 2))
            vals |= {float(k) for k in range(0, int(m["s_den"]) + 1)}   # small counts (tolerated, cohort sizes)
        c = truth.cap(ad, sid)
        if not math.isinf(c):
            vals.add(round(c, 2))
        sc = truth.scopes.loc[sid, "max_spend_usd"]
        if pd.notna(sc):
            vals.add(float(sc))
    for _, L in truth.lim.reset_index().iterrows():
        vals.add(float(L.max_spend_usd))
        if pd.notna(L.remaining_capacity):
            vals.add(float(L.remaining_capacity))
    for c in row["comparisons_json"]:
        for k in ("estimated_cost_usd", "available_for_test_usd"):
            if c.get(k) is not None:
                vals.add(float(c[k]))
        if c.get("estimated_cost_usd") is not None and c.get("available_for_test_usd") is not None:
            vals.add(round(abs(c["estimated_cost_usd"] - c["available_for_test_usd"]), 2))
    vals |= set(_nums(str(req.question)))
    for _, s in truth.deliv.iterrows():
        vals |= {float(s.impressions), float(s.clicks)}
    return vals


def _reported_set(raw: Raw, truth: CaseTruth) -> set[float]:
    """Every number in a row the case could see by as_of: its own deliveries and the peer benchmark
    deliveries, plus their outcome, secondary, A/B and video-segment rows (non-authoritative rows
    included: a rationale may quote a figure in order to reject it)."""
    a, dids = truth.req.as_of, truth.dids | truth.peer_dids
    frames = [raw.deliv[raw.deliv.delivery_id.isin(dids)]]
    for df in (raw.out, raw.sec, raw.ab, raw.seg):
        frames.append(df[df.delivery_id.isin(dids) & (df.reported_on <= a)])
    vals: set[float] = set()
    ads = raw.ads[raw.ads.ad_id.isin(truth.case_ads)]          # ad copy quoted in creative advice
    for col in ads.select_dtypes("object").columns:
        for txt in ads[col].dropna():
            vals |= set(_nums(str(txt)))
    for df in frames:
        for col in df.select_dtypes("number").columns:
            if not col.startswith("_"):
                vals |= {float(v) for v in df[col].dropna()}
    return vals


def _derived_values(truth: CaseTruth, row: dict) -> list[float]:
    """One arithmetic step (+ - x /) between two core facts: request terms, allocations, and each
    pair's spend / outcomes / value / secondary rate / per-$100 and per-outcome rates. A number
    matched only here is reported as derived, not warned about. It is deliberately one step: wider
    search would start matching invented numbers by coincidence."""
    req = truth.req
    core = {float(req.budget_usd), float(req.secondary_limit_pct), float(row["unallocated_budget_usd"]), 100.0}
    for x in ("outcome_value_usd", "incentive_cost_usd"):
        if pd.notna(req[x]):
            core.add(float(req[x]))
    if pd.notna(req.outcome_value_usd) and pd.notna(req.incentive_cost_usd):
        core.add(float(req.outcome_value_usd - req.incentive_cost_usd))
    core |= {float(a["allocation_usd"]) for a in row["allocations_json"]}
    for m in truth.pairs.values():
        for k in ("spend", "outcomes", "p_value", "s_value"):
            if m[k] is not None:
                core.add(float(m[k]))
        if m["outcomes"] and m["spend"]:
            core |= {round(100 * m["outcomes"] / m["spend"], 2), round(m["spend"] / m["outcomes"], 2)}
    for c in row["comparisons_json"]:
        for k in ("estimated_cost_usd", "available_for_test_usd"):
            if c.get(k) is not None:
                core.add(float(c[k]))
    core_l = sorted(core)
    out = set()
    for i, x in enumerate(core_l):
        for y in core_l[i:]:
            out |= {round(x + y, 2), round(abs(x - y), 2), round(x * y, 2)}
            if y:
                out.add(round(x / y, 2))
            if x:
                out.add(round(y / x, 2))
    return sorted(out)


def _is_derived(x: float, derived: list[float]) -> bool:
    import bisect
    i = bisect.bisect_left(derived, x - 0.011)
    return i < len(derived) and derived[i] <= x + 0.011


def _is_grounded(x: float, vals: set[float]) -> bool:
    return any(abs(x - v) <= max(TOL, 0.006 * abs(v)) or abs(x - round(v)) < 1e-9 or abs(x - round(v, 1)) < 1e-9
               for v in vals)


def evaluate_case(raw: Raw, req: pd.Series, row: dict | None, trace: dict | None) -> dict:
    hard, soft, steps = [], [], {}
    if row is None:
        return {"case_id": req.case_id, "verdict": "FAIL", "hard": ["missing from output.csv"], "soft": [],
                "steps": {}, "weakness": 100}
    truth = CaseTruth(raw, req)

    # ---- Evidence ----
    cited = [e["source_id"] for e in row["evidence_refs_json"]]
    cited += [c["comparison_id"] for c in row["comparisons_json"] if c.get("comparison_id")]
    cited += [c["source_id"] for c in row["creative_recommendations_json"] if c.get("source_id")]
    for c in row["comparisons_json"]:
        for a in c.get("arm_results", []):
            cited += a.get("delivery_ids", [])
    leaks, foreign = [], []
    for sid in cited:
        if sid in raw.known and str(raw.known[sid]) > req.as_of:
            leaks.append(f"{sid} (known {raw.known[sid]})")
        dl = raw.src_delivery.get(sid, sid if sid.startswith("delivery_") else None)
        if dl and dl not in set(raw.deliv[raw.deliv.scope_id.isin(truth.scopes.index)].delivery_id) | truth.peer_dids:
            foreign.append(sid)
        if sid.startswith("scope_") and sid not in truth.scopes.index:
            foreign.append(sid)
        if sid.startswith("ad_") and sid not in truth.case_ads:
            foreign.append(sid)
        if sid.startswith("ab-test_") and sid not in set(truth.ab.comparison_id):
            foreign.append(sid)
    if leaks:
        hard.append(f"CUTOFF: cited after as_of: {leaks}")
    if foreign:
        hard.append(f"EVIDENCE: cited records not in this case: {sorted(set(foreign))}")
    if trace:
        got = set(trace["retrieved"]["scopes"]), set(trace["retrieved"]["deliveries"])
        if got[0] != set(truth.scopes.index) or got[1] != truth.dids:
            hard.append("EVIDENCE: retrieved scopes/deliveries differ from the case's records at as_of")
    steps["evidence"] = f"{len(truth.scopes)} scopes, {len(truth.dids)} deliveries at as_of; {len(set(cited))} cited ids"

    # ---- Decision ----
    allocs = row["allocations_json"]
    total = sum(a["allocation_usd"] for a in allocs)
    if abs(total + float(row["unallocated_budget_usd"]) - float(req.budget_usd)) > 0.01:
        hard.append(f"BUDGET: {total} allocated + {row['unallocated_budget_usd']} unallocated != {req.budget_usd}")
    if float(row["unallocated_budget_usd"]) < -0.01:
        hard.append("BUDGET: negative unallocated")
    per_scope = defaultdict(float)
    for a in allocs:
        ad, sid, amt = a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"]
        per_scope[sid] += amt
        if sid not in truth.scopes.index:
            hard.append(f"ELIGIBILITY: {sid} is not a scope of this case")
            continue
        if truth.scopes.loc[sid, "eligible"] != 1:
            hard.append(f"ELIGIBILITY: {sid} not eligible")
        if ad not in truth.client_ads:
            hard.append(f"ELIGIBILITY: {ad} is not a client ad of {req.campaign_id}")
        m = truth.pairs.get((ad, sid))
        if m is None:
            hard.append(f"EVIDENCE: no delivery of {ad} in {sid} by as_of")
            continue
        if m["meets"] is not True:
            hard.append(f"SECONDARY: {ad}@{sid} funded but limit not confirmed met (status {m['s_status']}, {m['s_value']})")
        if m["p_status"] != "confirmed":
            hard.append(f"PRIMARY: {ad}@{sid} funded with primary {m['p_status']}")
        if (sid, ad) in truth.lim.index and amt > float(truth.lim.loc[(sid, ad)].max_spend_usd) + 1e-9:
            hard.append(f"LIMIT: {ad}@{sid} ${amt} > ad limit ${truth.lim.loc[(sid, ad)].max_spend_usd}")
        if amt > truth.cap(ad, sid) + 1e-9:
            hard.append(f"LIMIT: {ad}@{sid} ${amt} > cap ${round(truth.cap(ad, sid), 2)}")
    for sid, tot in per_scope.items():
        if sid in truth.scopes.index and pd.notna(truth.scopes.loc[sid, "max_spend_usd"]) \
                and tot > truth.scopes.loc[sid, "max_spend_usd"] + 1e-9:
            hard.append(f"LIMIT: {sid} total ${tot} > scope cap ${truth.scopes.loc[sid, 'max_spend_usd']}")
    # objective order (hard): a funded pair must not rank below a fundable pair left completely unfunded
    # that had room for money. Full-budget reservations: at most one, at full price, the best projected one.
    funded_keys = {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"] for a in allocs}
    fund = [k for k in truth.pairs if truth.fundable(*k)]
    if any(truth.pairs[k].get("price") is not None for k in truth.pairs):
        if len(allocs) > 1:
            hard.append(f"OBJECTIVE: {len(allocs)} reservations booked; they are alternatives (at most one)")
        for (ad, sid), amt in funded_keys.items():
            m = truth.pairs.get((ad, sid), {})
            if m.get("price") is not None and abs(amt - m["price"]) > 0.01:
                hard.append(f"OBJECTIVE: {ad}@{sid} booked at ${amt:g}, reservation price is ${m['price']:g}")
            if m.get("proj_net") is not None and m["proj_net"] <= 0:
                hard.append(f"OBJECTIVE: {ad}@{sid} booked with projected net value ${m['proj_net']:g} (not positive)")
    for x, amt in funded_keys.items():
        if x not in truth.pairs or not truth.fundable(*x):
            continue
        for y in fund:
            if y in funded_keys or truth.rank(*y) >= truth.rank(*x) - 1e-9:
                continue
            sc = truth.scopes.loc[y[1], "max_spend_usd"]
            scope_room = (sc - per_scope[y[1]] + (amt if x[1] == y[1] else 0)) if pd.notna(sc) else math.inf
            if min(truth.cap(*y), scope_room) >= 1:
                hard.append(f"OBJECTIVE: {x[0]}@{x[1]} funded ahead of better-ranked {y[0]}@{y[1]} "
                            f"({req.objective})")
                break
    # unused fundable capacity (soft): money left while a fundable pair still had room
    left = float(row["unallocated_budget_usd"])
    if left >= 1:
        funded = defaultdict(float, {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"] for a in allocs})
        for (ad, sid) in truth.pairs:
            if truth.fundable(ad, sid):
                sc = truth.scopes.loc[sid, "max_spend_usd"]
                room = min(truth.cap(ad, sid) - funded[(ad, sid)],
                           (sc - per_scope[sid]) if pd.notna(sc) else math.inf)
                if room >= 1:
                    soft.append(f"UNUSED: ${left:g} unallocated while {ad}@{sid} was fundable with ${room:g} room")
    steps["decision"] = (f"{len(allocs)} allocations, ${total:g} of ${req.budget_usd:g}; "
                         f"{sum(truth.fundable(*k) for k in truth.pairs)} fundable pairs at as_of")

    # ---- Reasoning ----
    mism = []
    for d in row["decision_metrics_json"]:
        k = (d["ad_variant_id"], d["scope"]["scope_id"])
        m = truth.pairs.get(k)
        if m is None:
            mism.append(f"{k}: no such pair at as_of")
            continue
        p, s = d["primary"], d["secondary"]
        if p["status"] != m["p_status"] or s["status"] != m["s_status"] or s.get("meets_limit") != m["meets"]:
            mism.append(f"{k}: status/meets {p['status']}/{s['status']}/{s.get('meets_limit')} vs "
                        f"{m['p_status']}/{m['s_status']}/{m['meets']}")
        for got, exp in ((p.get("value"), m["p_value"]), (s.get("value"), m["s_value"])):
            if (got is None) != (exp is None) or (got is not None and abs(got - exp) > TOL):
                mism.append(f"{k}: value {got} vs {exp}")
        if s["status"] == "pending" and s.get("value") is not None:
            hard.append(f"PENDING: {k} secondary pending but reported as a number")
    if mism:
        hard.append(f"METRICS: {mism[:4]}{' ...' if len(mism) > 4 else ''}")
    funded_keys = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocs}
    reported = {(d["ad_variant_id"], d["scope"]["scope_id"]) for d in row["decision_metrics_json"]}
    if funded_keys - reported:
        hard.append(f"METRICS: funded pairs without decision metrics: {sorted(funded_keys - reported)}")
    vis = set(truth.ab.comparison_id)
    an = {c["comparison_id"] for c in row["comparisons_json"] if c["status"] == "analyzed"}
    if an != vis:
        hard.append(f"COMPARISON: analyzed {sorted(an)} but visible completed tests are {sorted(vis)}")
    for c in row["comparisons_json"]:
        if c["status"] == "analyzed":
            for a in c.get("arm_results", []):
                m = truth.metrics(a["delivery_ids"])
                if (a.get("primary_value") is None) != (m["p_value"] is None) or \
                        (a.get("primary_value") is not None and abs(a["primary_value"] - m["p_value"]) > TOL) or \
                        a.get("meets_limit") != m["meets"]:
                    hard.append(f"COMPARISON: {c['comparison_id']} {a['arm_id']} results differ from recomputation")
        if c["status"] == "proposed" and c.get("estimated_cost_usd") is not None:
            if abs(c.get("available_for_test_usd", -1) - float(row["unallocated_budget_usd"])) > 0.01:
                hard.append("TEST: available_for_test_usd != unallocated budget")
            if c.get("fits_budget") != (c["estimated_cost_usd"] <= c["available_for_test_usd"] + 1e-9):
                hard.append("TEST: fits_budget inconsistent with cost and availability")
    if trace:
        if trace["narrative_source"] == "fallback":
            soft.append("NARRATIVE: deterministic fallback text (no accepted model reply)")
        else:
            acc = next((a for a in reversed(trace["llm_attempts"]) if a.get("reply")), None)
            n_asks = len(extract_asks(req.question))
            got = len({a["ask_id"] for a in (acc or {}).get("reply", {}).get("answers", [])})
            if acc and got < n_asks:
                soft.append(f"ASKS: answered {got} of {n_asks} asks")
    words = len(row["rationale"].split())
    if words > 120:
        soft.append(f"LENGTH: rationale {words} words")
    vals = _grounded_set(truth, row) | _reported_set(raw, truth)
    ung = sorted({x for x in _nums(row["rationale"]) if not _is_grounded(x, vals)})
    derived = _derived_values(truth, row) if ung else []
    der = [x for x in ung if _is_derived(x, derived)]
    ung = [x for x in ung if x not in der]
    steps["grounding"] = {"derived_one_step": der, "untraceable": ung}
    if ung:
        soft.append(f"GROUNDING: numbers in rationale not traceable to evidence: {ung[:6]}")
    steps["reasoning"] = (f"{len(row['decision_metrics_json'])} metric rows recomputed, {len(mism)} mismatches; "
                          f"{len(an)}/{len(vis)} completed tests analyzed; "
                          f"{sum(c['status'] == 'proposed' for c in row['comparisons_json'])} proposed")

    verdict = "FAIL" if hard else ("WARN" if soft else "PASS")
    weights = {"NARRATIVE": 4, "ASKS": 3, "UNUSED": 3, "GROUNDING": 2, "LENGTH": 1}
    weakness = 10 * len(hard) + sum(weights.get(s.split(":")[0], 1) for s in soft) \
        + (len(ung) if ung else 0)
    return {"case_id": req.case_id, "verdict": verdict, "hard": hard, "soft": soft, "steps": steps,
            "weakness": weakness, "words": words}


# ---------------- io ----------------

def read_output(path: Path, case_ids: set[str]) -> tuple[dict, list[str]]:
    problems = []
    raw_text = path.read_bytes()
    if b"\r\n" in raw_text:
        problems.append("file uses CRLF line endings (LF required)")
    try:
        raw_text.decode("utf-8")
    except UnicodeDecodeError:
        problems.append("file is not valid UTF-8")
    rows = {}
    with path.open(encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        if r.fieldnames != COLUMNS:
            problems.append(f"header mismatch: {r.fieldnames}")
        for rec in r:
            cid = rec["case_id"]
            if cid in rows:
                problems.append(f"duplicate case_id {cid}")
            for c in COLUMNS:
                if c.endswith("_json"):
                    try:
                        v = json.loads(rec[c])
                    except json.JSONDecodeError:
                        problems.append(f"{cid}.{c}: invalid JSON")
                        v = []
                    if not (isinstance(v, list) and all(isinstance(x, dict) for x in v)):
                        problems.append(f"{cid}.{c}: not an array of objects")
                    if "\n" in rec[c]:
                        problems.append(f"{cid}.{c}: JSON not single-line")
                    rec[c] = v if isinstance(v, list) else []
            try:
                rec["unallocated_budget_usd"] = float(rec["unallocated_budget_usd"])
            except ValueError:
                problems.append(f"{cid}: unallocated_budget_usd not numeric")
                rec["unallocated_budget_usd"] = math.nan
            rows[cid] = rec
    missing, extra = case_ids - set(rows), set(rows) - case_ids
    if missing:
        problems.append(f"{len(missing)} scored case_ids missing")
    if extra:
        problems.append(f"{len(extra)} unknown case_ids")
    return rows, problems


def write_report(results: list[dict], file_problems: list[str], meta: dict, path: Path) -> None:
    v = Counter(r["verdict"] for r in results)
    n = len(results)
    hard_kinds = Counter(h.split(":")[0] for r in results for h in r["hard"])
    soft_kinds = Counter(s.split(":")[0] for r in results for s in r["soft"])
    weakest = sorted(results, key=lambda r: (-r["weakness"], r["case_id"]))[:5]
    L = ["# Evaluation report", "",
         f"Run: `{meta['run']}` · output: `{meta['output']}` · requests: {n} · evaluator: `code/evaluation/main.py`", "",
         "## Summary", "",
         f"| Verdict | Cases | Share |", "| --- | --- | --- |"]
    for k in ("PASS", "WARN", "FAIL"):
        L.append(f"| {k} | {v.get(k, 0)} | {100 * v.get(k, 0) / max(n, 1):.1f}% |")
    L += ["", f"**Hard-check pass rate (PASS + WARN): {100 * (v.get('PASS', 0) + v.get('WARN', 0)) / max(n, 1):.1f}%.** "
          "WARN means every constraint and cutoff check passed but a soft quality finding was raised.", "",
          "File-level checks: " + ("all passed (header, UTF-8, LF, one row per scored case_id, single-line JSON arrays of objects)."
                                   if not file_problems else "; ".join(file_problems[:10])), "",
          "Hard findings by type: " + (", ".join(f"{k} {c}" for k, c in hard_kinds.most_common()) or "none") + ".",
          "Soft findings by type: " + (", ".join(f"{k} {c}" for k, c in soft_kinds.most_common()) or "none") + ".", "",
          f"Rationale numbers: {sum(len(r['steps'].get('grounding', {}).get('derived_one_step', [])) for r in results)} "
          f"accepted as one-step arithmetic on case facts; "
          f"{sum(len(r['steps'].get('grounding', {}).get('untraceable', [])) for r in results)} untraceable "
          f"(in {sum(bool(r['steps'].get('grounding', {}).get('untraceable')) for r in results)} cases).", "",
          "## How each case is reviewed", "",
          "The evaluator re-reads the raw SQLite tables and re-implements the cutoff, versioning, metric and cap logic "
          "independently of the agent (it imports none of the agent's metric or allocation code).", "",
          "- **Evidence.** Every cited record (reports, limits, tests, segments, deliveries) must be known on or before "
          "`as_of` and belong to this case's scopes, campaign or deliveries. The trace's retrieved scopes and deliveries "
          "must equal the case's records at `as_of`.",
          "- **Reasoning.** Each decision-metric row is recomputed from the qualifying, latest-by-cutoff reports "
          "(status, value, `meets_limit`); pending values must be `null`. Completed A/B tests visible at `as_of` must all be "
          "analyzed, with arm results matching a recomputation. Proposed-test cost and budget fit must be internally "
          "consistent. Every number in the rationale must be traceable: either reported in a row the case could see "
          "(its own or peer-benchmark deliveries and their outcome, secondary, A/B and video-segment rows) or one arithmetic "
          "step (+ − × ÷) from core facts (request terms, allocations, pair spend/outcomes/value/rates). One-step derived "
          "numbers are counted but not warned about; anything else is a GROUNDING warning. Every ask in the request must "
          "be answered.",
          "- **Decision.** The budget must reconcile; every funded pair must be a client ad in an eligible scope with a "
          "confirmed primary result and a secondary metric confirmed to meet the limit; ad limits in force, fulfillment "
          "capacity and scope caps must hold. A funded pair must not rank below a better fundable pair left unfunded "
          "(objective order; signed per-ad contributions from the ad limit in force or dated question terms are used when "
          "the request has no outcome value; full-budget reservations are booked at most once, at full price, only with "
          "positive projected net value). Unallocated money while a fundable pair still had room is flagged.", "",
          "## Five weakest plans", ""]
    for r in weakest:
        L.append(f"- **{r['case_id']}** ({r['verdict']}, weakness {r['weakness']}): " +
                 "; ".join(r["hard"] + r["soft"]))
    L += ["", "## Verdict per case", "", "| case_id | verdict | reason | evidence | reasoning | decision |",
          "| --- | --- | --- | --- | --- | --- |"]
    esc = lambda t: str(t).replace("|", "\\|")
    for r in sorted(results, key=lambda r: int(re.sub(r"\D", "", r["case_id"]) or 0)):
        reason = "; ".join(r["hard"] + r["soft"]) or "All evidence, reasoning and decision checks passed."
        L.append(f"| {r['case_id']} | {r['verdict']} | {esc(reason)} | {esc(r['steps'].get('evidence', ''))} | "
                 f"{esc(r['steps'].get('reasoning', ''))} | {esc(r['steps'].get('decision', ''))} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="agent run dir (code/runs/<id>) with traces/ and run.json")
    ap.add_argument("--output", help="CSV to evaluate (default: the run's output path)")
    ap.add_argument("--which", choices=["scored", "sample"], default="scored")
    ap.add_argument("--no-traces", action="store_true")
    ap.add_argument("--report", default=str(CODE / "evaluation" / "evaluation.md"))
    a = ap.parse_args()
    run = Path(a.run).resolve() if a.run else None
    out = Path(a.output).resolve() if a.output else REPO / json.loads((run / "run.json").read_text())["output"]
    reqs = pd.read_csv(DATA / ("marketing_requests.csv" if a.which == "scored" else "sample_marketing_requests.csv"))
    reqs["as_of"] = pd.to_datetime(reqs.as_of).dt.strftime("%Y-%m-%d")   # raw tables store ISO TEXT dates
    raw = Raw()
    rows, problems = read_output(out, set(reqs.case_id))
    results = []
    for _, req in reqs.iterrows():
        trace = None
        if run and not a.no_traces:
            p = run / "traces" / f"{req.case_id}.json"
            trace = json.loads(p.read_text()) if p.exists() else None
        r = evaluate_case(raw, req, rows.get(req.case_id), trace)
        if run and not a.no_traces and trace is None:
            r["hard"].append("TRACE: missing")
            r["verdict"] = "FAIL"
        results.append(r)
    meta = {"run": str(run.relative_to(REPO)) if run else "-", "output": str(out.relative_to(REPO)) if out.is_relative_to(REPO) else str(out)}
    write_report(results, problems, meta, Path(a.report))
    summary = {"n": len(results), **Counter(r["verdict"] for r in results), "file_problems": problems,
               "hard_kinds": Counter(h.split(":")[0] for r in results for h in r["hard"]),
               "soft_kinds": Counter(s.split(":")[0] for r in results for s in r["soft"]),
               "weakest": [(r["case_id"], r["verdict"], r["weakness"], r["hard"] + r["soft"])
                           for r in sorted(results, key=lambda r: (-r["weakness"], r["case_id"]))[:5]]}
    Path(a.report).with_suffix(".json").write_text(json.dumps({"summary": summary, "cases": results}, indent=1,
                                                              default=str), encoding="utf-8")
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
