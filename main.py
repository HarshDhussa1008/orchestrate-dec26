"""Entry point: generate campaign plans.

  python3 code/main.py                         # full scored run -> ./output.csv (repo root)
  python3 code/main.py --limit 20 --seed 1     # 20 stratified scored requests -> code/runs/<id>/output.csv
  python3 code/main.py --which sample          # 37 sample requests (for checking against worked plans)
  ORCH_LLM=ollama python3 code/main.py ...     # choose the model backend chain (see agent/llm.py)

Per run, code/runs/<run_id>/ gets: output.csv, traces/<case_id>.json, llm_calls.jsonl, run.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent.llm import UsageLedger, build_chain  # noqa: E402
from agent.plan import PROMPT_VERSION, make_plan  # noqa: E402
from common.config import OUTPUT_COLUMNS, REQ  # noqa: E402
from common.data import load_requests  # noqa: E402
from common.log import CODE_ROOT, REPO_ROOT, get_logger  # noqa: E402

log = get_logger("main")


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(OUTPUT_COLUMNS)
        for r in rows:
            w.writerow([json.dumps(r[c], ensure_ascii=False, separators=(",", ":")) if c.endswith("_json") else r[c]
                        for c in OUTPUT_COLUMNS])


def pick(reqs, limit: int | None, seed: int, cases: list[str] | None):
    if cases:
        return reqs[reqs[REQ.case_id].isin(cases)]
    if not limit or limit >= len(reqs):
        return reqs
    # Stratified by objective and operator, so a small run covers every request type.
    strata = reqs.groupby([REQ.objective, REQ.secondary_operator], group_keys=False)
    first = strata.apply(lambda g: g.sample(1, random_state=seed))
    rest = reqs.drop(first.index).sample(max(0, limit - len(first)), random_state=seed)
    return reqs.loc[sorted(first.index.tolist() + rest.index.tolist())].head(limit)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["scored", "sample"], default="scored")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--llm", help="backend chain, e.g. claude-cli,ollama (default: $ORCH_LLM)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--run-id", default=time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--allow-fallback", action="store_true",
                    help="let a case use the deterministic fallback text when no model backend can answer "
                         "(default: allowed for partial runs, NOT for the full scored run)")
    a = ap.parse_args()

    run_dir = CODE_ROOT / "runs" / a.run_id
    (run_dir / "traces").mkdir(parents=True, exist_ok=True)
    chain = build_chain(a.llm, ledger=UsageLedger(run_dir / "llm_calls.jsonl"), use_cache=not a.no_cache)
    reqs = pick(load_requests(a.which), a.limit, a.seed, a.cases)
    full_scored = a.which == "scored" and not a.limit and not a.cases
    log.info("run %s: %d %s requests, backends=%s, prompt=%s", a.run_id, len(reqs), a.which, chain.active, PROMPT_VERSION)

    rows, failures, t0 = {}, {}, time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        require_model = full_scored and not a.allow_fallback
        futs = {pool.submit(make_plan, case, chain, require_model): case[REQ.case_id] for _, case in reqs.iterrows()}
        for i, f in enumerate(as_completed(futs), 1):
            cid = futs[f]
            try:
                row, trace = f.result()
            except Exception as e:  # a failed case is recorded, never silently filled in
                failures[cid] = repr(e)
                log.error("%s failed: %r", cid, e)
                continue
            rows[cid] = row
            (run_dir / "traces" / f"{cid}.json").write_text(json.dumps(trace, ensure_ascii=False, indent=1), encoding="utf-8")
            if i % 10 == 0 or i == len(futs):
                log.info("%d/%d done (%.0fs)", i, len(futs), time.time() - t0)

    ordered = [rows[c] for c in reqs[REQ.case_id] if c in rows]
    out_path = REPO_ROOT / "output.csv" if full_scored and not failures else run_dir / "output.csv"
    write_csv(ordered, out_path)
    meta = {"run_id": a.run_id, "which": a.which, "n_requests": len(reqs), "n_ok": len(rows), "failures": failures,
            "backends": chain.active, "prompt_version": PROMPT_VERSION, "seconds": round(time.time() - t0, 1),
            "output": str(out_path.relative_to(REPO_ROOT))}
    (run_dir / "run.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log.info("wrote %s (%d rows, %d failures)", out_path, len(ordered), len(failures))
    if full_scored and failures:
        log.error("full run had failures; output.csv NOT written to repo root. Fix and rerun.")
        sys.exit(1)


if __name__ == "__main__":
    main()
