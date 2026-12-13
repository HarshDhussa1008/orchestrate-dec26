"""Deterministic greedy allocator.

Fund fundable candidates in rank order (best primary metric first). Each gets
min(its ad cap, what is left of its scope cap, what is left of the budget).
Amounts are whole dollars, rounded down, so the plan never exceeds a cap.
Anything not backed by a fundable candidate stays unallocated.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from agent.metrics import Candidate


@dataclass
class Allocation:
    ad_id: str
    scope_id: str
    amount: int
    binding: str          # which cap stopped it: ad_cap | scope_cap | budget | capacity


def allocate(cands: list[Candidate], budget: float, objective: str) -> tuple[list[Allocation], int]:
    budget_left = math.floor(budget + 1e-9)
    scope_left: dict[str, float] = {}
    allocs: list[Allocation] = []
    ranked = sorted((c for c in cands if c.fundable), key=lambda c: (c.rank_key(objective), c.scope_id, c.ad_id))
    if any(c.reservation_price is not None for c in ranked):
        # Full-budget reservations are alternatives: book at most one, at its full price, and only if
        # every cap leaves room for the whole booking. Otherwise leave the money unallocated.
        for c in ranked:
            p = c.reservation_price
            if p is None:
                continue
            room = min(x for x in (c.ad_cap, c.scope_cap, budget_left,
                                   c.ad_capacity_units * c.spend / c.outcomes
                                   if c.ad_capacity_units is not None and c.outcomes else None) if x is not None)
            if room + 1e-9 >= p and p == math.floor(p):
                allocs.append(Allocation(c.ad_id, c.scope_id, int(p), "reservation"))
                budget_left -= int(p)
                break
        return allocs, budget_left
    for c in ranked:
        if budget_left <= 0:
            break
        if c.scope_id not in scope_left:
            scope_left[c.scope_id] = math.inf if c.scope_cap is None else c.scope_cap
        # Insertion order is the tie-break for naming the binding cap: a specific cap
        # (ad, capacity, scope) is reported before "budget" when they are equal.
        limits = {}
        if c.ad_cap is not None:
            limits["ad_cap"] = c.ad_cap
        if c.ad_capacity_units is not None and c.outcomes:
            limits["capacity"] = c.ad_capacity_units * c.spend / c.outcomes
        limits["scope_cap"] = scope_left[c.scope_id]
        limits["budget"] = budget_left
        binding, cap = min(limits.items(), key=lambda kv: kv[1])
        amount = int(math.floor(cap + 1e-9))
        if amount <= 0:
            continue
        allocs.append(Allocation(c.ad_id, c.scope_id, amount, binding))
        budget_left -= amount
        scope_left[c.scope_id] -= amount
    return allocs, budget_left


def check_plan(allocs: list[Allocation], unallocated: float, cands: list[Candidate], budget: float) -> list[str]:
    """Independent re-check used by the agent and the evaluator. Returns violations."""
    by_key = {(c.ad_id, c.scope_id): c for c in cands}
    errs = []
    total = sum(a.amount for a in allocs)
    if abs(total + unallocated - budget) > 0.01:
        errs.append(f"budget does not reconcile: {total} + {unallocated} != {budget}")
    scope_tot: dict[str, float] = {}
    for a in allocs:
        c = by_key.get((a.ad_id, a.scope_id))
        if c is None:
            errs.append(f"{a.ad_id}@{a.scope_id}: no delivery evidence for this pair")
            continue
        if not c.client:
            errs.append(f"{a.ad_id}: not a client ad")
        if not c.eligible:
            errs.append(f"{a.scope_id}: scope not eligible")
        if c.meets_limit is not True:
            errs.append(f"{a.ad_id}@{a.scope_id}: secondary limit not confirmed as met ({c.secondary_status})")
        if c.ad_cap is not None and a.amount > c.ad_cap + 1e-9:
            errs.append(f"{a.ad_id}@{a.scope_id}: {a.amount} exceeds ad cap {c.ad_cap}")
        scope_tot[a.scope_id] = scope_tot.get(a.scope_id, 0) + a.amount
        if c.scope_cap is not None and scope_tot[a.scope_id] > c.scope_cap + 1e-9:
            errs.append(f"{a.scope_id}: total {scope_tot[a.scope_id]} exceeds scope cap {c.scope_cap}")
    return errs
