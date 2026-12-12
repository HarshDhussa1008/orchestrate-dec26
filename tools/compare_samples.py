"""Compare deterministic allocations with the 37 worked sample plans."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd  # noqa: E402

from agent.allocator import allocate  # noqa: E402
from agent.metrics import build_candidates  # noqa: E402
from common.config import DATASET_DIR  # noqa: E402
from common.data import case_evidence, load_requests  # noqa: E402

reqs = load_requests("sample")
gold = pd.read_csv(DATASET_DIR / "sample_output.csv").set_index("case_id")
exact = unal_ok = 0
for _, c in reqs.iterrows():
    cands = build_candidates(c, case_evidence(c))
    allocs, left = allocate(cands, c.budget_usd, c.objective)
    mine = sorted((a.ad_id, a.scope_id, a.amount) for a in allocs)
    g = sorted((a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"])
               for a in json.loads(gold.loc[c.case_id, "allocations_json"]))
    ok = mine == g
    exact += ok
    unal_ok += abs(left - float(gold.loc[c.case_id, "unallocated_budget_usd"])) < 0.01
    if not ok or "-v" in sys.argv:
        print(f"{c.case_id}: {'OK ' if ok else 'DIFF'} mine={mine} U={left} | gold={g} U={gold.loc[c.case_id, 'unallocated_budget_usd']}")
print(f"\nexact allocation match: {exact}/{len(reqs)}   unallocated match: {unal_ok}/{len(reqs)}")
