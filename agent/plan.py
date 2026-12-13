"""Build one campaign plan: deterministic core + one model call for narrative.

Pipeline per case:
  1. retrieve   case_evidence(case)                 (cut to as_of; leak-checked)
  2. compute    build_candidates -> allocate -> check_plan   (deterministic)
  3. facts      compact JSON of everything the model may reference
  4. model      ONE call: rationale, analyzed-test findings, proposed tests,
                creative recommendations (strict JSON schema)
  5. validate   unknown IDs, wrong comparison IDs, missing required parts;
                one retry with the errors fed back; else deterministic fallback
  6. assemble   output.csv row. Every number in it comes from step 2 or from
                arithmetic on values the model extracted (test prices, dates).
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict
from datetime import date, timedelta

import pandas as pd

from agent.allocator import allocate, check_plan
from agent.llm import FallbackChain, LLMError, LLMRequest
from agent.metrics import Candidate, build_candidates, summarize
from common.config import REQ
from common.data import case_evidence, load_brief

PROMPT_VERSION = "plan-v3.3"

SYSTEM = """You are the analyst on a marketing agency's budget review. You receive a JSON fact sheet for ONE client request.
All numbers, eligibility checks, limits and the budget allocation in it were computed by deterministic code from evidence
reported on or before the request's as_of date. The allocation is FINAL: do not change, add or second-guess amounts.

Your job is to write the narrative parts of the plan, using only the fact sheet:
- decision: at most 2 sentences and 60 words. What is funded, where, how much, and why it fits the client's goal,
  budget and secondary limit (name the binding cap). Mention a pending result only if it affects the decision.
- answers: one entry per item in facts.asks, by ask_id, each at most 2 sentences and 50 words. Answer that ask
  directly and concretely (a figure, an ad, a place, a yes/no). Figures such as cushions, per-$100 rates, gaps or
  what one more failure would do are precomputed in the facts: use them. If an ask is about a test or creative,
  the answer summarises it and the detail goes in proposed_tests / creative_recommendations.
  Answers are read right after the decision: never repeat what the decision or an earlier answer already said.
  If the decision fully answers an ask (e.g. "which ad, where, how much"), its answer is exactly "Covered above."
- Style: plain sentences, money as $12 or $12.50 (never "USD"), rates as 5.45%, IDs as given.
- analyzed_comparisons: one entry per completed A/B test listed in facts.completed_tests (use its comparison_id).
  State what varied and what was held fixed, from the test's own description; give credit to a specific element only
  if the test isolated it. finding: how both metrics moved for each arm, which arms meet the limit, and whether this
  changes the plan.
- proposed_tests: ONLY if the request asks for a test, experiment, follow-up or what to test next, or more evidence
  would change the decision. Short arm names, what varies, what stays fixed, and a decision_rule naming the primary
  and secondary results that would switch the plan. If the request states a test price, fill price_per_arm_usd,
  arms_count and one_time_fees_usd (numbers copied from the request; do not add them up). If it states a date the
  result is needed by, fill result_needed_by (YYYY-MM-DD) and delivery_days/reporting_days if stated.
- Peer ads (ads with source "peer", and facts.peer_benchmarks) may inspire a creative idea, but use peer performance
  as a benchmark only if the goal, audience and measurement window are comparable; say so explicitly when they are not
  (peer reports often measure a different event, as their measurement_definition shows).
- creative_recommendations: only when the request asks about the creative, a new creative, an edit, or a test of a
  creative element. Cite the exact line of copy, image detail or video timestamp (mm:ss–mm:ss from the segment data)
  in reference, and the source ID it came from in source_id.
Use only IDs that appear in the fact sheet. Never invent numbers; if a value is null/pending, say it is pending.
Claims made by decks, dashboards, charts or reviewers in the request: only describe what such a source credited if a
matching row is in non_authoritative_outcome_rows or restated_outcome_rows. If there is no such row, say the fact sheet
has no record of that claim and base the answer on the confirmed results; never guess which ad or number it credited.
When you attribute a number to an ad, it must be that ad's own value in the candidates or completed_tests."""

_S = {"type": "string"}
_SN = {"type": ["string", "null"]}
_NN = {"type": ["number", "null"]}
_SA = {"type": "array", "items": _S}
SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["decision", "answers", "analyzed_comparisons", "proposed_tests", "creative_recommendations"],
    "properties": {
        "decision": _S,
        "answers": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["ask_id", "answer"],
            "properties": {"ask_id": {"type": "integer"}, "answer": _S}}},
        "analyzed_comparisons": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["comparison_id", "varied", "held_fixed", "finding"],
            "properties": {"comparison_id": _S, "varied": _SA, "held_fixed": _SA, "finding": _S}}},
        "proposed_tests": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["arms", "varied", "held_fixed", "decision_rule", "price_per_arm_usd", "arms_count",
                         "one_time_fees_usd", "result_needed_by", "delivery_days", "reporting_days"],
            "properties": {"arms": _SA, "varied": _SA, "held_fixed": _SA, "decision_rule": _S,
                           "price_per_arm_usd": _NN, "arms_count": _NN, "one_time_fees_usd": _NN,
                           "result_needed_by": _SN, "delivery_days": _NN, "reporting_days": _NN}}},
        "creative_recommendations": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["ad_variant_id", "element", "proposed_change", "reference", "reason", "source_id"],
            "properties": {"ad_variant_id": _SN, "element": _S, "proposed_change": _S, "reference": _SN,
                           "reason": _S, "source_id": _SN}}},
    },
}


# ---------------- helpers ----------------

def _clean(x):
    """JSON-safe: numpy/pandas scalars -> python, NaN -> None, floats that are whole -> int."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (pd.Timestamp, date)):
        return str(x.date() if isinstance(x, pd.Timestamp) else x)
    if hasattr(x, "item"):
        x = x.item()
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return None
        return int(x) if x.is_integer() else round(x, 2)
    return x


def _ms(ms) -> str:
    s = int(ms) // 1000
    return f"{s // 60:02d}:{s % 60:02d}"


def _what_if(c: dict, op: str, limit: float) -> dict:
    """Precomputed sensitivity figures the requests often ask for."""
    num, den, v = c.get("secondary_num"), c.get("secondary_den"), c.get("secondary_value")
    if v is None or not den:
        return {}
    one_more = round(100 * (num + 1) / den, 2)
    if op == "<=":
        tol = math.floor(limit * den / 100 + 1e-9) - num     # extra failures still within limit, same cohort
    else:
        tol = num - math.ceil(limit * den / 100 - 1e-9)       # successes that could be lost and still pass
    return {"cushion_pp": round((limit - v) if op == "<=" else (v - limit), 2),
            "rate_if_one_more_count_same_cohort": one_more,
            "rate_if_one_fewer_count_same_cohort": round(100 * (num - 1) / den, 2) if num >= 1 else None,
            "additional_counts_tolerated_same_cohort": int(tol)}


# ---------------- asks ----------------

# Sentences that start with one of these verbs (or end in "?") ask for something the plan must answer.
# Sentences starting with Count/Credit/Use/Require/Keep/Round/Account are definitions or constraints to obey.
_ASK_VERBS = {
    "explain", "give", "decide", "propose", "report", "check", "review", "say", "suggest", "assess", "specify",
    "divide", "compare", "book", "recommend", "find", "calculate", "reconcile", "inspect", "state", "show", "match",
    "design", "identify", "reserve", "build", "apply", "work", "put", "pick", "select", "approve", "translate",
    "turn", "price", "commit", "draft", "sketch", "rebuild", "recover", "read", "tell", "stress-test", "split",
    "fund", "choose", "estimate", "name", "list", "describe", "determine", "justify", "quantify", "confirm",
    "rank", "allocate", "place", "flag", "write", "outline", "test", "verify", "prioritize", "prioritise", "lay",
}


def extract_asks(question: str) -> list[str]:
    sents = re.split(r"(?<=[.?!])\s+(?=[A-Z‘“'\"])", question.strip())
    asks = []
    for sent in sents:
        words = re.findall(r"[A-Za-z][A-Za-z-]*", sent)
        if not words:
            continue
        first = words[0].lower()
        if first == "then" and len(words) > 1:
            first = words[1].lower()
        if sent.rstrip().endswith("?") or first in _ASK_VERBS:
            asks.append(sent.strip())
    return asks or [question.strip()]


# ---------------- facts ----------------

def build_facts(case: pd.Series, ev: dict, cands: list[Candidate], allocs, unallocated) -> dict:
    op, limit = case[REQ.secondary_operator], float(case[REQ.secondary_limit_pct])
    scopes = ev["scopes"].set_index("scope_id")

    def scope_label(sid):
        s = scopes.loc[sid]
        return " / ".join(str(s[k]) for k in ("country", "region", "audience", "platform", "channel", "os", "language")
                          if pd.notna(s[k]))

    cand_rows = []
    for c in cands:
        d = c.to_dict()
        row = {k: d[k] for k in ("ad_id", "scope_id", "client", "eligible", "scope_cap", "ad_cap", "ad_capacity_units",
                                 "delivery_ids", "spend", "outcomes", "primary_status", "primary_value",
                                 "secondary_num", "secondary_den", "secondary_value", "secondary_status",
                                 "meets_limit", "pending_until", "fundable", "outcome_refs", "secondary_refs",
                                 "limit_refs", "flags")}
        if c.unit_value is not None:
            row.update({"signed_unit_value": c.unit_value, "signed_terms_source": c.unit_value_source,
                        "reservation_price": c.reservation_price, "projected_outcomes": c.projected_outcomes,
                        "projected_net_value": c.projected_net})
        row["scope"] = scope_label(c.scope_id)
        if c.outcomes and c.spend:
            row["outcomes_per_100_usd"] = round(100 * c.outcomes / c.spend, 2)
            if c.primary_value is not None and case[REQ.objective] == "net_value":
                row["net_value_per_usd"] = round(c.primary_value / c.spend, 2)
        row.update(_what_if(d, op, limit))
        cand_rows.append(row)

    tests = []
    ab = ev["ab_tests"]
    for cid, g in ab.groupby("comparison_id"):
        arms = []
        for arm, ga in g.groupby("arm_id"):
            m = summarize(case, ev, list(ga["delivery_id"]))
            ads = sorted(set(ev["deliveries"].loc[ev["deliveries"]["delivery_id"].isin(ga["delivery_id"]), "ad_id"]))
            arms.append({"arm_id": arm, "ad_ids": ads, "assignment": ga["assignment_method"].iloc[0],
                         "changed_element": ga["changed_element"].iloc[0], "held_fixed": ga["held_fixed"].iloc[0],
                         **{k: m[k] for k in ("delivery_ids", "spend", "outcomes", "primary_value", "primary_status",
                                              "secondary_num", "secondary_den", "secondary_value",
                                              "secondary_status", "meets_limit", "pending_until")}})
        tests.append({"comparison_id": cid, "reported_on": g["reported_on"].iloc[0], "arms": arms})

    seg_rows = []
    for _, s in ev["video_segments"].iterrows():
        ad = ev["deliveries"].set_index("delivery_id").loc[s["delivery_id"], "ad_id"]
        seg_rows.append({"segment_report_id": s["segment_report_id"], "delivery_id": s["delivery_id"], "ad_id": ad,
                         "window": f"{_ms(s['segment_start_ms'])}–{_ms(s['segment_end_ms'])}",
                         "start_ms": s["segment_start_ms"], "end_ms": s["segment_end_ms"],
                         "playbacks_at_start": s["playbacks_at_start"], "playbacks_at_end": s["playbacks_at_end"],
                         "cta_clicks": s["cta_clicks"],
                         "cta_clicks_per_100_playbacks_at_start":
                             round(100 * s["cta_clicks"] / s["playbacks_at_start"], 2) if s["playbacks_at_start"] else None})

    peers = []
    ps = ev["peer_scopes"].set_index("scope_id") if len(ev["peer_scopes"]) else None
    for _, d in ev["peer_deliveries"].iterrows():
        o = ev["outcomes"][ev["outcomes"]["delivery_id"] == d["delivery_id"]]
        sc = ev["secondary"][ev["secondary"]["delivery_id"] == d["delivery_id"]]
        s_ = ps.loc[d["scope_id"]]
        peers.append({
            "delivery_id": d["delivery_id"], "ad_id": d["ad_id"], "scope_id": d["scope_id"],
            "scope": " / ".join(str(s_[k]) for k in ("country", "region", "audience", "platform", "channel", "language")
                                if pd.notna(s_[k])),
            "delivery_date": d["delivery_date"], "spend": d["spend_usd"], "impressions": d["impressions"],
            "clicks": d["clicks"],
            "reports": o[["report_id", "event", "stage", "count", "status", "measurement_definition"]].to_dict("records"),
            "secondary": sc[["report_id", "metric", "numerator", "denominator", "window_days", "status"]].to_dict("records"),
        })

    used_ads = {c.ad_id for c in cands} | set(ev["peer_deliveries"]["ad_id"])
    def _txt(v):  # NaN is truthy, so `v or ""` is not enough
        return v if isinstance(v, str) and v else None

    ads = [{"ad_id": a["ad_id"], "source": a["ad_source"], "brand": _txt(a["brand"]), "cta": _txt(a["cta"]),
            "copy": (_txt(a["ad_copy"]) or "")[:600] or None, "media_path": _txt(a["media_path"])}
           for _, a in ev["ads"].iterrows() if a["ad_id"] in used_ads or a["campaign_id"] == case[REQ.campaign_id]]

    nonauth = ev["outcomes_all_visible"]
    nonauth = nonauth[~nonauth["authoritative"]]
    restated = ev["outcomes_all_visible"]
    restated = restated[restated["authoritative"] & restated.duplicated(["delivery_id", "event", "stage"], keep=False)]

    return _clean({
        "request": {k: case[k] for k in (REQ.case_id, REQ.campaign_id, REQ.question, REQ.as_of, REQ.decision_deadline,
                                         REQ.budget_usd, REQ.objective, REQ.success_event, REQ.outcome_value_usd,
                                         REQ.incentive_cost_usd, REQ.secondary_metric, REQ.secondary_operator,
                                         REQ.secondary_limit_pct)},
        "asks": [{"ask_id": i, "ask": a} for i, a in enumerate(extract_asks(case[REQ.question]), 1)],
        "brief": load_brief(case[REQ.campaign_id]),
        "funding_rule": "Fund only client ads in eligible scopes whose primary result is confirmed and whose secondary "
                        "metric is confirmed and meets the limit; fill in rank order up to the lowest of ad cap, "
                        "remaining scope cap and remaining budget.",
        "allocation_final": [asdict(a) for a in allocs],
        "unallocated_budget_usd": unallocated,
        "candidates": cand_rows,
        "completed_tests": tests,
        "video_segments": seg_rows,
        "peer_benchmarks": peers,
        "ads": ads,
        "limits_in_force": ev["limits"].to_dict("records"),
        "limits_announced_not_yet_effective": ev["limits_upcoming"].to_dict("records"),
        "non_authoritative_outcome_rows": nonauth[["report_id", "delivery_id", "event", "count", "reported_on",
                                                   "measurement_definition"]].to_dict("records"),
        "restated_outcome_rows": restated[["report_id", "delivery_id", "event", "count", "reported_on",
                                           "measurement_definition"]].to_dict("records"),
    })


def known_ids(facts: dict) -> set[str]:
    blob = json.dumps(facts)
    return set(re.findall(r"\b(?:case|campaign|scope|delivery|ad|ad-limit|outcome-report|secondary-report|ab-test|arm|"
                          r"video-segment)_\d+\b", blob))


# ---------------- validation ----------------

_ID_RE = re.compile(r"\b(?:scope|delivery|ad|ad-limit|outcome-report|secondary-report|ab-test|arm|video-segment)_\d+\b")


def validate(reply: dict, facts: dict) -> list[str]:
    errs = []
    ids = known_ids(facts)
    unknown = sorted(set(_ID_RE.findall(json.dumps(reply))) - ids)
    if unknown:
        errs.append(f"IDs not in the fact sheet: {unknown}")
    want = {t["comparison_id"] for t in facts["completed_tests"]}
    got = [c["comparison_id"] for c in reply.get("analyzed_comparisons", [])]
    if set(got) != want:
        errs.append(f"analyzed_comparisons must cover exactly {sorted(want)}; got {got}")
    for t in reply.get("proposed_tests", []):
        if t.get("result_needed_by"):
            try:
                date.fromisoformat(t["result_needed_by"])
            except ValueError:
                errs.append(f"result_needed_by not YYYY-MM-DD: {t['result_needed_by']}")
    want_asks = {a["ask_id"] for a in facts["asks"]}
    got_asks = [a["ask_id"] for a in reply.get("answers", [])]
    if sorted(got_asks) != sorted(want_asks):
        errs.append(f"answers must cover each ask_id exactly once: expected {sorted(want_asks)}, got {got_asks}")
    for a in reply.get("answers", []):
        if not a["answer"].strip():
            errs.append(f"ask {a['ask_id']}: empty answer")
        elif _words(a["answer"]) > 50:
            errs.append(f"SOFT ask {a['ask_id']}: answer too long ({_words(a['answer'])} words; max 50)")
    dec = reply.get("decision", "")
    if not dec.strip():
        errs.append("empty decision")
    elif _words(dec) > 60:
        errs.append(f"SOFT decision too long ({_words(dec)} words; max 60)")
    if re.search(r"\bUSD\s?\d", json.dumps(reply)):
        errs.append('SOFT write money as $12, not "USD 12"')
    return errs


def _words(t: str) -> int:
    return len(t.split())


def _sentences(t: str) -> int:
    # Count sentence ends, ignoring decimals ("5.45%") and IDs.
    return max(1, len(re.findall(r"[.?!](?=\s+[A-Z(\"“$]|\s*$)", t.strip())))


def compose_rationale(reply: dict) -> str:
    """Decision first, then one short answer per ask, in ask order."""
    # "Covered above." marks an ask the decision already answers; drop it wherever the model put it.
    strip = lambda t: re.sub(r"\s*\bCovered above\.?\s*", " ", t, flags=re.I).strip()
    answers = [strip(a["answer"]) for a in sorted(reply.get("answers", []), key=lambda a: a["ask_id"])]
    return " ".join(x for x in [strip(reply["decision"]), *answers] if x).strip()


# ---------------- assembly ----------------

def _decision_metrics(case, cands: list[Candidate]) -> list[dict]:
    op, limit = case[REQ.secondary_operator], float(case[REQ.secondary_limit_pct])
    obj = case[REQ.objective]
    unit = {"cost_per_outcome": "USD", "net_value": "USD", "max_confirmed_outcomes": "count"}[obj]
    rows = []
    for c in cands:
        if not c.client:
            continue
        rows.append({
            "ad_variant_id": c.ad_id, "scope": {"scope_id": c.scope_id},
            "spend_usd": c.spend, "qualifying_outcomes": c.outcomes,
            "primary": {"name": obj, "value": c.primary_value, "unit": unit, "status": c.primary_status},
            "secondary": {"name": case[REQ.secondary_metric], "value": c.secondary_value, "unit": "percent",
                          "status": c.secondary_status, "operator": op, "limit": limit, "meets_limit": c.meets_limit},
            "eligible_scope": c.eligible,
        })
    return _clean(rows)


def _evidence_refs(case, facts, cands, allocs, reply) -> list[dict]:
    refs = [{"source_id": case[REQ.case_id],
             "detail": f"${_clean(case[REQ.budget_usd])} budget; {case[REQ.secondary_metric]} "
                       f"{case[REQ.secondary_operator]} {_clean(case[REQ.secondary_limit_pct])}%; as_of {facts['request']['as_of']}"}]
    funded = {(a.ad_id, a.scope_id) for a in allocs}
    for c in cands:
        if not c.client:
            continue
        tag = f"{c.ad_id} in {c.scope_id}"
        for r in c.outcome_refs:
            refs.append({"source_id": r, "detail": f"{tag}: {_clean(c.outcomes)} qualifying outcomes on ${_clean(c.spend)}"
                         if c.primary_status == "confirmed" else f"{tag}: primary result {c.primary_status}"})
        for r in c.secondary_refs:
            refs.append({"source_id": r, "detail": f"{tag}: {case[REQ.secondary_metric]} "
                         + (f"{_clean(c.secondary_num)}/{_clean(c.secondary_den)} = {_clean(c.secondary_value)}%"
                            if c.secondary_status == "confirmed"
                            else f"{c.secondary_status}" + (f", expected {c.pending_until}" if c.pending_until else ""))})
        for r in c.limit_refs:
            refs.append({"source_id": r, "detail": f"{tag}: ad limit ${_clean(c.ad_cap)}"})
        if (c.ad_id, c.scope_id) in funded and c.scope_cap is not None:
            refs.append({"source_id": c.scope_id, "detail": f"scope cap ${_clean(c.scope_cap)}"})
    for t in facts["completed_tests"]:
        refs.append({"source_id": t["comparison_id"], "detail": f"completed A/B test reported {t['reported_on']}"})
    for n in facts["non_authoritative_outcome_rows"]:
        refs.append({"source_id": n["report_id"],
                     "detail": f"not a qualifying count: {n['event']} = {n['count']} on {n['delivery_id']} "
                               f"({(n['measurement_definition'] or '').split('.')[0]})"})
    for n in facts["restated_outcome_rows"]:
        refs.append({"source_id": n["report_id"],
                     "detail": f"version of {n['delivery_id']} {n['event']} reported {n['reported_on']}: {n['count']}"})
    for cr in reply.get("creative_recommendations", []):
        if cr.get("source_id"):
            refs.append({"source_id": cr["source_id"], "detail": f"creative evidence: {cr.get('reference') or cr['element']}"})
    seen, out = set(), []
    for r in refs:
        if r["source_id"] not in seen:
            seen.add(r["source_id"])
            out.append(r)
    return out


def _test_feasibility(t: dict, unallocated: float, as_of: date) -> dict:
    out = {}
    price, n, fees = t.get("price_per_arm_usd"), t.get("arms_count") or len(t.get("arms") or []) or None, t.get("one_time_fees_usd")
    if price is not None and n:
        out["estimated_cost_usd"] = _clean(price * n + (fees or 0))
        out["available_for_test_usd"] = _clean(unallocated)
        out["fits_budget"] = out["estimated_cost_usd"] <= unallocated + 1e-9
    if t.get("result_needed_by"):
        need = date.fromisoformat(t["result_needed_by"])
        days = (t.get("delivery_days") or 0) + (t.get("reporting_days") or 0)
        out["fits_deadline"] = (as_of + timedelta(days=days)) <= need if days else None
    return out


def _fallback_reply(facts: dict) -> dict:
    """Deterministic text when no model reply passes validation. Logged as a fallback in the trace."""
    alloc = facts["allocation_final"]
    parts = [f"Fund {a['ad_id']} in {a['scope_id']} with ${a['amount']}" for a in alloc] or ["Fund nothing"]
    return {
        "decision": "; ".join(parts) + f". ${facts['unallocated_budget_usd']} stays unallocated because no other "
                    "eligible ad has a confirmed result that meets the secondary limit.",
        "answers": [],
        "analyzed_comparisons": [{"comparison_id": t["comparison_id"], "varied": [t["arms"][0]["changed_element"][:200]],
                                  "held_fixed": [t["arms"][0]["held_fixed"][:200]],
                                  "finding": "; ".join(f"{a['arm_id']}: primary {a['primary_value']}, secondary "
                                                       f"{a['secondary_value']}% (meets limit: {a['meets_limit']})"
                                                       for a in t["arms"])}
                                 for t in facts["completed_tests"]],
        "proposed_tests": [], "creative_recommendations": [],
    }


class ModelUnavailable(RuntimeError):
    """No backend could answer (e.g. plan usage limit, Ollama down). Raised only with require_model=True."""


def make_plan(case: pd.Series, chain: FallbackChain, require_model: bool = False) -> tuple[dict, dict]:
    """Returns (output_row, trace). With require_model, a case whose model step cannot run at all
    raises ModelUnavailable instead of silently using the deterministic fallback text."""
    ev = case_evidence(case)
    cands = build_candidates(case, ev)
    allocs, unallocated = allocate(cands, float(case[REQ.budget_usd]), case[REQ.objective])
    violations = check_plan(allocs, unallocated, cands, float(case[REQ.budget_usd]))
    if violations:
        raise AssertionError(f"{case[REQ.case_id]}: allocator produced an invalid plan: {violations}")
    facts = build_facts(case, ev, cands, allocs, unallocated)

    prompt = "FACT SHEET (JSON):\n" + json.dumps(facts, ensure_ascii=False, separators=(",", ":"))
    attempts, reply, source, best_soft = [], None, "fallback", None
    for attempt in range(2):
        req = LLMRequest(system=SYSTEM, prompt=prompt, schema=SCHEMA, purpose=f"{PROMPT_VERSION}#{attempt}",
                         case_id=case[REQ.case_id])
        try:
            resp = chain.complete(req)
        except LLMError as e:
            attempts.append({"attempt": attempt, "error": str(e)})
            if require_model:
                raise ModelUnavailable(f"{case[REQ.case_id]}: {e}") from e
            break
        if resp.data is None:                       # offline backend
            attempts.append({"attempt": attempt, "provider": resp.provider, "note": "no model output"})
            break
        errs = validate(resp.data, facts)
        hard = [e for e in errs if not e.startswith("SOFT ")]
        attempts.append({"attempt": attempt, "provider": resp.provider, "model": resp.model, "cache_hit": resp.cache_hit,
                         "validation_errors": errs, "reply": resp.data})
        if not hard:
            # Soft issues (length, money style) earn one retry but never cost us a correct reply.
            best_soft = (resp.data, f"{resp.provider}:{resp.model}")
            if not errs or attempt == 1:
                reply, source = best_soft
                break
        elif attempt == 1 and best_soft:
            reply, source = best_soft
            break
        prompt += ("\n\nYOUR PREVIOUS REPLY WAS REJECTED:\n- " + "\n- ".join(e.removeprefix("SOFT ") for e in errs)
                   + "\nFix these and reply again.")
    if reply is None:
        reply = _fallback_reply(facts)

    as_of = pd.Timestamp(case[REQ.as_of]).date()
    test_by_id = {t["comparison_id"]: t for t in facts["completed_tests"]}
    comparisons = []
    for c in reply["analyzed_comparisons"]:
        t = test_by_id[c["comparison_id"]]
        comparisons.append({"status": "analyzed", "comparison_id": c["comparison_id"],
                            "arms": [a["arm_id"] for a in t["arms"]], "varied": c["varied"],
                            "held_fixed": c["held_fixed"], "finding": c["finding"],
                            "arm_results": [{k: a[k] for k in ("arm_id", "ad_ids", "delivery_ids", "spend", "outcomes",
                                                               "primary_value", "primary_status", "secondary_num",
                                                               "secondary_den", "secondary_value", "secondary_status",
                                                               "meets_limit")} for a in t["arms"]]})
    for t in reply["proposed_tests"]:
        comparisons.append({"status": "proposed", "comparison_id": None, "arms": t["arms"], "varied": t["varied"],
                            "held_fixed": t["held_fixed"], **_test_feasibility(t, unallocated, as_of),
                            "decision_rule": t["decision_rule"]})

    row = {
        "case_id": case[REQ.case_id],
        "allocations_json": [{"ad_variant_id": a.ad_id, "scope": {"scope_id": a.scope_id}, "allocation_usd": a.amount}
                             for a in allocs],
        "unallocated_budget_usd": unallocated,
        "decision_metrics_json": _decision_metrics(case, cands),
        "creative_recommendations_json": reply["creative_recommendations"],
        "comparisons_json": _clean(comparisons),
        "evidence_refs_json": _evidence_refs(case, facts, cands, allocs, reply),
        "rationale": compose_rationale(reply),
    }
    trace = {
        "case_id": case[REQ.case_id], "prompt_version": PROMPT_VERSION, "narrative_source": source,
        "retrieved": {k: (sorted(v[c].astype(str).unique().tolist()) if len(v) else [])
                      for k, v, c in [("scopes", ev["scopes"], "scope_id"), ("deliveries", ev["deliveries"], "delivery_id"),
                                      ("outcome_reports", ev["outcomes"], "report_id"),
                                      ("secondary_reports", ev["secondary"], "report_id"),
                                      ("ab_tests", ev["ab_tests"], "comparison_id"),
                                      ("video_segments", ev["video_segments"], "segment_report_id"),
                                      ("limits", ev["limits"], "limit_id")]},
        "candidates": _clean([c.to_dict() for c in cands]),
        "allocations": [asdict(a) for a in allocs], "unallocated": unallocated, "plan_violations": violations,
        "llm_attempts": attempts,
    }
    return row, trace
