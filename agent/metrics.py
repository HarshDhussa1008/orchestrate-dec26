"""Deterministic metrics per (ad, scope) candidate, from evidence already cut to as_of.

Formulas (checked against the worked sample plans):
  cost_per_outcome        spend / qualifying outcomes                  (72 / 12 = 6.0)
  net_value               outcomes * (value - incentive) - spend       (19 * 26 - 58 = 436)
  max_confirmed_outcomes  qualifying outcome count
  secondary rate          numerator / denominator * 100                (3 / 25 = 12.0)

Only authoritative, current outcome versions with event == success_event and
stage == "outcome" count. A pending version (NULL count) makes the whole
candidate's primary metric pending; a pending secondary makes meets_limit None.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import pandas as pd

from common.config import REQ


def _num(x) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) or pd.isna(x) else float(x)


@dataclass
class Candidate:
    ad_id: str
    scope_id: str
    client: bool                      # ad belongs to this campaign (not a peer ad)
    eligible: bool                    # scope eligible == 1
    scope_cap: float | None           # case_scopes.max_spend_usd (None = no scope cap)
    ad_cap: float | None              # ad limit in force for (scope, ad), USD
    ad_capacity_units: float | None   # remaining fulfillment capacity, if limited
    delivery_ids: list[str] = field(default_factory=list)
    spend: float = 0.0
    impressions: int = 0
    clicks: int = 0
    outcomes: float | None = None     # None = no authoritative report / pending
    primary_status: str = "unavailable"
    primary_value: float | None = None
    secondary_num: float | None = None
    secondary_den: float | None = None
    secondary_value: float | None = None
    secondary_status: str = "unavailable"
    meets_limit: bool | None = None
    outcome_refs: list[str] = field(default_factory=list)
    secondary_refs: list[str] = field(default_factory=list)
    limit_refs: list[str] = field(default_factory=list)
    pending_until: str | None = None  # latest settles_on among pending reports
    flags: list[str] = field(default_factory=list)

    @property
    def fundable(self) -> bool:
        return (self.client and self.eligible and self.primary_status == "confirmed"
                and (self.outcomes or 0) > 0 and self.meets_limit is True
                and self.max_fundable() > 0)

    def max_fundable(self) -> float:
        caps = [c for c in (self.scope_cap, self.ad_cap) if c is not None]
        if self.ad_capacity_units is not None and self.outcomes:
            # Fulfillment capacity in units -> dollars at the observed cost per outcome.
            caps.append(self.ad_capacity_units * self.spend / self.outcomes)
        return min(caps) if caps else math.inf

    def rank_key(self, objective: str) -> float:
        """Smaller is better (sorted ascending)."""
        if not self.outcomes or not self.spend:
            return math.inf
        if objective == "net_value":
            return -(self.primary_value or 0) / self.spend          # net value per dollar
        return self.spend / self.outcomes                           # cost per outcome (also for max outcomes)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["fundable"] = self.fundable
        d["max_fundable"] = None if math.isinf(self.max_fundable()) else self.max_fundable()
        return d


def _passes(value: float, op: str, limit: float) -> bool:
    return value <= limit + 1e-9 if op == "<=" else value >= limit - 1e-9


def summarize(case: pd.Series, ev: dict[str, pd.DataFrame], delivery_ids: list[str]) -> dict:
    """Primary and secondary metrics for any set of deliveries (a candidate or an A/B arm)."""
    objective = case[REQ.objective]
    value = _num(case.get(REQ.outcome_value_usd))
    incentive = _num(case.get(REQ.incentive_cost_usd)) or 0.0
    op, limit = case[REQ.secondary_operator], float(case[REQ.secondary_limit_pct])
    dr = ev["deliveries"][ev["deliveries"]["delivery_id"].isin(delivery_ids)]
    r = {"delivery_ids": sorted(delivery_ids), "spend": float(dr["spend_usd"].sum()),
         "impressions": int(dr["impressions"].sum()), "clicks": int(dr["clicks"].sum()),
         "outcomes": None, "primary_status": "unavailable", "primary_value": None,
         "secondary_num": None, "secondary_den": None, "secondary_value": None,
         "secondary_status": "unavailable", "meets_limit": None, "pending_until": None,
         "outcome_refs": [], "secondary_refs": [], "flags": []}

    out = ev["outcomes"]
    o = out[(out["event"] == case[REQ.success_event]) & (out["stage"] == "outcome")
            & out["delivery_id"].isin(delivery_ids)]
    oa = o[o["authoritative"]]
    r["outcome_refs"] = list(oa["report_id"])
    if len(o) > len(oa):
        r["flags"].append("non_authoritative_outcome_rows_ignored:" + ",".join(o.loc[~o["authoritative"], "report_id"]))
    if len(oa) == 0:
        if len(o):
            r["flags"].append("only_non_authoritative_outcomes")
    elif (oa["status"] == "pending").any():
        r["primary_status"] = "pending"
        st = oa.loc[oa["status"] == "pending", "settles_on"]
        r["pending_until"] = str(st.max().date()) if st.notna().any() else None
    else:
        r["primary_status"] = "confirmed"
        r["outcomes"] = float(oa["count"].sum())
        if len(set(oa["delivery_id"])) < len(set(delivery_ids)):
            r["flags"].append("some_deliveries_missing_outcome_report")
        if objective == "net_value":
            if value is None:
                r["flags"].append("outcome_value_missing")
            else:
                r["primary_value"] = round(r["outcomes"] * (value - incentive) - r["spend"], 2)
        elif objective == "max_confirmed_outcomes":
            r["primary_value"] = r["outcomes"]
        elif r["outcomes"]:
            r["primary_value"] = round(r["spend"] / r["outcomes"], 2)

    sec = ev["secondary"]
    sr = sec[(sec["metric"] == case[REQ.secondary_metric]) & sec["delivery_id"].isin(delivery_ids)]
    r["secondary_refs"] = list(sr["report_id"])
    if len(sr) and (sr["status"] == "pending").any():
        r["secondary_status"] = "pending"
        st = sr.loc[sr["status"] == "pending", "settles_on"]
        if st.notna().any():
            r["pending_until"] = max(filter(None, [r["pending_until"], str(st.max().date())]))
    elif len(sr):
        r["secondary_num"], r["secondary_den"] = float(sr["numerator"].sum()), float(sr["denominator"].sum())
        if r["secondary_den"] > 0:
            r["secondary_status"] = "confirmed"
            r["secondary_value"] = round(100 * r["secondary_num"] / r["secondary_den"], 2)
            r["meets_limit"] = _passes(r["secondary_value"], op, limit)
    return r


def build_candidates(case: pd.Series, ev: dict[str, pd.DataFrame]) -> list[Candidate]:
    scopes = ev["scopes"].set_index("scope_id")
    ads = ev["ads"]
    client_ads = set(ads.loc[(ads["ad_source"] == "campaign") & (ads["campaign_id"] == case[REQ.campaign_id]), "ad_id"])
    limits = ev["limits"].set_index(["scope_id", "ad_id"])
    cands = []
    for (ad, sid), grp in ev["deliveries"].groupby(["ad_id", "scope_id"], sort=True):
        s = scopes.loc[sid]
        c = Candidate(ad_id=ad, scope_id=sid, client=ad in client_ads, eligible=s["eligible"] == 1,
                      scope_cap=_num(s["max_spend_usd"]), ad_cap=None, ad_capacity_units=None)
        if (sid, ad) in limits.index:
            lim = limits.loc[(sid, ad)]
            c.ad_cap, c.ad_capacity_units = _num(lim["max_spend_usd"]), _num(lim["remaining_capacity"])
            c.limit_refs.append(lim["limit_id"])
        for k, v in summarize(case, ev, list(grp["delivery_id"])).items():
            setattr(c, k, v)
        cands.append(c)
    return cands
