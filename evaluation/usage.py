"""Generate evaluation/usage_report.md from a run's llm_calls.jsonl.

  python3 code/evaluation/usage.py --run code/runs/final-500
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent
REPO = CODE.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--report", default=str(CODE / "evaluation" / "usage_report.md"))
    a = ap.parse_args()
    run = Path(a.run).resolve()
    meta = json.loads((run / "run.json").read_text())
    calls = [json.loads(line) for line in (run / "llm_calls.jsonl").read_text().splitlines() if line.strip()]
    n_req = meta["n_requests"]

    def bucket():
        return defaultdict(float)

    per = defaultdict(lambda: {"new": bucket(), "replay": bucket()})
    failed = defaultdict(int)
    for c in calls:
        if c.get("error"):
            failed[c.get("backend") or "?"] += 1
            continue
        key = (c["provider"], c["model"])
        b = per[key]["replay" if c.get("cache_hit") else "new"]
        b["calls"] += 1
        b["input"] += c.get("input_tokens", 0)
        b["cache_write"] += c.get("cache_write_tokens", 0)
        b["cache_read"] += c.get("cache_read_tokens", 0)
        b["output"] += c.get("output_tokens", 0)
        b["cost"] += c.get("cost_usd") or 0.0

    def tot(b):
        return b["input"] + b["cache_write"] + b["cache_read"] + b["output"]

    def line(name, b):
        t = tot(b)
        return (f"| {name} | {int(b['calls'])} | {int(b['input'] + b['cache_write'] + b['cache_read']):,} "
                f"({int(b['input']):,} / {int(b['cache_write']):,} / {int(b['cache_read']):,}) | {int(b['output']):,} | "
                f"{int(t):,} | {t / n_req:,.0f} | ${b['cost']:.2f} | ${b['cost'] / n_req:.4f} |")

    hdr = ("| Model | Calls | Input tokens (uncached / cache write / cache read) | Output tokens | Total tokens | "
           "Tokens per request | Est. cost (list price) | Est. cost per request |\n| --- | --- | --- | --- | --- | --- | --- | --- |")
    allnew, allrep = bucket(), bucket()
    L = ["# Token usage and cost report", "",
         f"Run: `{run.relative_to(REPO)}` (the run that produced the submitted `{meta['output']}`) · "
         f"requests: **{n_req}** · prompt version `{meta['prompt_version']}` · backends configured: {', '.join(meta['backends'])}",
         "", "## Providers and models", ""]
    for (prov, model) in per:
        L.append(f"- **{prov}**, model `{model}`")
    L += ["", "All per-request averages divide by the number of requests in the run "
          f"({n_req}). Input tokens include the fixed prompt that `claude -p` adds to every call, as reported by the CLI.", ""]
    L += ["## Model calls made during this run", "", hdr]
    for (prov, model), d in per.items():
        L.append(line(f"{model}", d["new"]))
        for k, v in d["new"].items():
            allnew[k] += v
    L.append(line("**Total**", allnew))
    L += ["", "## Replies replayed from the on-disk cache", "",
          "These requests had byte-identical prompts in an earlier run of the same prompt version (the 20-request pilot, "
          "a full run stopped at 60/500 for a retrieval fix, a full run cut short by the plan's usage limit, or the full "
          "run before the signed-contribution fix); the reply was replayed with no model call. Their tokens were spent in "
          "those runs and are listed so that the total behind the submitted plans is complete.", "",
          "Not included: development calls under earlier prompt versions (pilots plan-v1 to plan-v3.2, $2.96 at list "
          "price) and calls that failed outright when the usage limit was hit (no tokens returned). Across every run of the "
          "project, new model calls total $22.26 at list price: pilots $2.96, the limit-hit run $13.22 (its replies are reused "
          "above), the first complete run $5.63 and this run $0.45.", "", hdr]
    for (prov, model), d in per.items():
        L.append(line(f"{model}", d["replay"]))
        for k, v in d["replay"].items():
            allrep[k] += v
    L.append(line("**Total**", allrep))
    both = bucket()
    for k in set(allnew) | set(allrep):
        both[k] = allnew[k] + allrep[k]
    L += ["", "## Overall (made + replayed)", "", hdr, line("**All models**", both), ""]
    if failed:
        L += [f"Failed attempts (no tokens reported, retried or fell through to the next backend): "
              f"{', '.join(f'{k}: {v}' for k, v in failed.items())}.", ""]
    L += ["## Cost basis", "",
          "- No API key was used. The model step ran through `claude -p` (Claude Code in headless mode) signed in with "
          "the participant's Claude subscription (`authMethod: oauth_token`). Usage counts toward that plan's limits.",
          "- The dollar figures are the CLI's own `total_cost_usd` estimates at API **list prices** (`costBasis: \"list\"`), "
          "an equivalent cost for comparison rather than an amount billed.",
          "- The local Ollama fallback was configured but not needed in this run; it has no per-token cost.",
          "", "## Reproducibility", "",
          "- Allocations, eligibility, limits, metrics and test arithmetic are deterministic code; rerunning gives identical values.",
          "- Narrative fields come from the model. With the cache in `code/cache/llm/` present, a rerun replays every reply "
          "and reproduces `output.csv` byte for byte at zero cost. Without it, wording can differ between runs; validation "
          "keeps IDs and asked items consistent.", ""]
    Path(a.report).write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {a.report}: {int(allnew['calls'])} new calls, {int(allrep['calls'])} replayed, "
          f"list-price ${allnew['cost']:.2f} new / ${both['cost']:.2f} overall")


if __name__ == "__main__":
    main()
