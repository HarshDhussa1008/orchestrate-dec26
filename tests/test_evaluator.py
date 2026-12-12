"""The evaluator must pass the worked plans and fail deliberately broken ones."""
import csv
import json
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent
REPO = CODE.parent


def _evaluate(csv_path, tmp_path):
    report = tmp_path / "eval.md"
    subprocess.run([sys.executable, str(CODE / "evaluation" / "main.py"), "--output", str(csv_path), "--which", "sample",
                    "--no-traces", "--report", str(report)], check=True, capture_output=True)
    return {c["case_id"]: c for c in json.loads(report.with_suffix(".json").read_text())["cases"]}


def test_gold_plans_have_no_hard_failures(tmp_path):
    res = _evaluate(REPO / "dataset" / "sample_output.csv", tmp_path)
    assert [c for c, r in res.items() if r["verdict"] == "FAIL"] == []


def test_sabotaged_plans_fail(tmp_path):
    rows = list(csv.DictReader(open(REPO / "dataset" / "sample_output.csv", encoding="utf-8")))
    for r in rows:
        if r["case_id"] == "case_01":   # over the $55 ad limit
            a = json.loads(r["allocations_json"]); a[0]["allocation_usd"] = 65
            r["allocations_json"], r["unallocated_budget_usd"] = json.dumps(a), "5"
        if r["case_id"] == "case_02":   # cites a report from after as_of
            e = json.loads(r["evidence_refs_json"]); e.append({"source_id": "outcome-report_5211", "detail": "x"})
            r["evidence_refs_json"] = json.dumps(e)
        if r["case_id"] == "case_03":   # funds the ad that fails the secondary limit
            r["allocations_json"] = json.dumps([{"ad_variant_id": "ad_08", "scope": {"scope_id": "scope_115"},
                                                 "allocation_usd": 73}])
        if r["case_id"] == "case_04":   # budget does not reconcile
            r["unallocated_budget_usd"] = "0"
    p = tmp_path / "bad.csv"
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    res = _evaluate(p, tmp_path)
    assert all(res[c]["verdict"] == "FAIL" for c in ("case_01", "case_02", "case_03", "case_04"))
    assert any(h.startswith("CUTOFF") for h in res["case_02"]["hard"])
    assert any(h.startswith("SECONDARY") for h in res["case_03"]["hard"])
