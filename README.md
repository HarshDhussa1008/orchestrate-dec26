# Are the Campaigns Working? (HackerRank Orchestrate, December 2026)

An agent that recommends which client ads to fund, where to run them and how to split each client's remaining budget,
for the 500 scored requests; plus an independent evaluator that reviews every plan from evidence retrieval to decision.

## Setup

Python 3.10+ and the supplied `dataset/` folder of the challenge repository.

```bash
pip install -r code/requirements.txt      # pandas, pytest
```

Model access needs **no API key**. The model step uses one of these backends (see "Model step" below):

- **`claude -p`** (Claude Code CLI, signed in with a Claude subscription). Install Claude Code and run `claude` once to log in.
- **Ollama** (local): `ollama pull qwen2.5:14b-instruct` and keep `ollama serve` running.

## Reproduce

From the repository root:

```bash
python3 code/main.py                                        # 500 scored requests -> ./output.csv
python3 code/evaluation/main.py --run code/runs/<run_id>    # -> code/evaluation/evaluation.md (+ .json)
python3 code/evaluation/usage.py --run code/runs/<run_id>   # -> code/evaluation/usage_report.md
python3 -m pytest -q code/tests                             # 27 tests
```

`main.py` prints the run id and writes `code/runs/<run_id>/` with one trace per case (`traces/<case_id>.json`), the
model-call ledger (`llm_calls.jsonl`) and `run.json`. The submitted run is `code/runs/final-500-v2/`. `output.csv` is
written to the repository root only by a full scored run with no failed cases. Partial runs (`--limit 20`,
`--cases case_80 case_76`, `--which sample`) write inside their run directory. Choose backends with
`ORCH_LLM=claude-cli,ollama` (default), `ORCH_LLM=ollama`, or `ORCH_LLM=offline` (no model; tests only).

## How it works

```
request ─► retrieve (as_of cut, leak-checked) ─► metrics per (ad, scope) ─► allocate ─► check_plan
                                                                               │
                                     fact sheet (JSON) ◄────────────────────────┘
                                            │
                       one model call: decision + one answer per ask, A/B findings,
                       proposed tests, creative recommendations   (strict JSON schema)
                                            │
                        validate (IDs, asks, tests) ─► retry once ─► output row + trace
```

**1. Evidence at the cutoff** (`common/data.py`). A row is usable only if it was known on or before the request's
`as_of` (inclusive: the sample plans cite reports dated on `as_of`, never after). The rules, each checked against the
data:
- Restated reports: the latest version known by `as_of` wins.
- Non-qualifying rows never replace a qualifying count, even when newer: dashboard exports, placeholders, provisional
  counts and planning-deck labels. They stay visible and are cited as such (e.g. a deck crediting 184 outcomes to the
  wrong ad).
- A NULL value with `settles_on` is pending: reported as `null`/`pending`, never as 0 or as a later number.
- Ad limits apply from `effective_on`. A limit announced before the cutoff but effective later is listed, not applied.
- Competitor ("peer") deliveries sit in shared scopes without a `case_id`. They are retrieved as benchmarks for the
  campaign's peer ads and are never funding candidates.

`case_evidence()` assembles one request's evidence and raises if any row is known after `as_of`.

**2. Deterministic decision** (`agent/metrics.py`, `agent/allocator.py`).
- Metrics per (ad, scope): cost per outcome = spend / qualifying outcomes; net value = outcomes × (value − incentive) −
  spend, ranked per dollar; max confirmed outcomes = count. Secondary rate = numerator / denominator × 100.
- Signed per-ad contributions: 16 net-value requests have no `outcome_value_usd`. The value per outcome is then read
  from the ad limit in force ("Signed account finance terms for this full $P booking. Contribution is $V …"), or from
  dated terms in the question if they are effective by `as_of`. "Next-cycle" revisions that take effect after `as_of`
  are never used. Limit-based terms are full-budget reservations, booked at most once and at full price, and only with
  positive projected net value: floor(P × outcomes / spend) × (V − incentive) − P.
- An (ad, scope) pair is fundable only if all of these hold: a client ad, in an eligible scope, with a confirmed
  primary result, and a secondary metric *confirmed* to meet the limit. A pending secondary blocks funding.
- Greedy fill in rank order, up to the lowest of: the ad limit in force, fulfilment capacity (units × observed cost per
  outcome), what is left of the scope cap, and what is left of the budget. Whole dollars, rounded down. The rest stays
  in `unallocated_budget_usd`.
- `check_plan()` re-checks every plan independently. Run on the 37 sample requests, this logic reproduces **all 37**
  worked allocations and **270/270** worked decision-metric rows.

**3. Model step** (`agent/llm.py`, `agent/plan.py`). One call per request with a compact JSON fact sheet:
- request, brief, candidates with metrics, final allocation and binding caps;
- completed A/B tests with recomputed arm results;
- video segments with CTA clicks per 100 playbacks, ad copy, peer benchmarks;
- non-qualifying and restated rows;
- precomputed what-ifs (cushion, rate with one more or one fewer count, counts still tolerated).

The model never decides a number that goes into the CSV. It writes:
- `decision` (≤ 60 words) plus one `answer` per *ask*. Asks are extracted from the question by code, so no
  sub-question is skipped. The rationale is the decision followed by the answers.
- Findings for every completed A/B test visible at `as_of`: what varied, what was held fixed, how both metrics moved.
  Credit goes to a specific element only if the test isolated it.
- Proposed tests: arms, what varies, what is held fixed, and a decision rule on both metrics. When the request gives
  prices or dates, the model copies the figures and code computes `estimated_cost_usd`, `available_for_test_usd` (the
  unallocated budget after rollout), `fits_budget` and `fits_deadline`.
- Creative recommendations citing the exact copy line, image detail or video timestamp.

The validator rejects these as hard errors: IDs not in the fact sheet, missing or extra analyzed tests, and unanswered
asks. Length and money-style issues are soft errors. Any error earns one retry with the errors fed back. If no reply
without hard errors arrives, a deterministic fallback text is used and flagged in the trace.

Backends (`ORCH_LLM`), tried in order:
- `claude-cli`: `claude -p --output-format json --json-schema …`, with tools disabled and no session saved. It runs in
  an empty directory with `--setting-sources project --strict-mcp-config`, so no user hooks or MCP servers load.
  Default model `sonnet` (`ORCH_CLAUDE_MODEL`).
- `ollama`: local HTTP API, `temperature 0`, fixed seed, schema via `format` (`ORCH_OLLAMA_MODEL`, `OLLAMA_HOST`).

Replies are cached in `code/cache/llm/`, keyed on backend, model, prompt and schema. Every attempt (including failures
and cache hits) goes to `llm_calls.jsonl`.

## How comparisons are used

Completed A/B tests come from `ab_tests.sqlite` and are joined to their arms' deliveries. Only tests reported by
`as_of` are used. Each arm's primary and secondary results are recomputed with the same rules as funding candidates
(pooled when an arm has several deliveries), and they are reported in `comparisons_json[].arm_results`. The model
explains what changed, what was held fixed, how both metrics moved per arm, which arms meet the limit, and whether the
result changes the plan. The allocation itself always follows the deterministic rules, so a cheaper arm that misses
the secondary limit is not funded. Proposed tests are a plan for the client to consider later and never move money in
today's allocation.

## How the evaluator reviews decisions

`code/evaluation/main.py` is independent of the agent. It re-reads the raw SQLite tables and re-implements the cutoff,
versioning, metric and cap logic. For each scored case it checks:

- **Evidence.**
  - Every cited record was known by `as_of` and belongs to the case (or is a peer benchmark of its campaign).
  - The trace's retrieved scopes and deliveries equal the case's records at `as_of`.
- **Reasoning.**
  - Every decision-metric row matches a recomputation (status, value, `meets_limit`), and pending values are `null`.
  - Every completed test visible at `as_of` is analyzed, with matching arm results.
  - Proposed-test cost and budget fit are consistent.
  - Every ask is answered.
  - Numbers in the rationale are traceable: either reported in a row visible to the case, or one arithmetic step
    from core facts.
- **Decision.**
  - The budget reconciles.
  - Funded pairs are client ads in eligible scopes, with confirmed primary results and secondary metrics that meet the
    limit.
  - Ad limits in force, capacity and scope caps hold.
  - Objective order: no funded pair may rank below a better fundable pair left unfunded. Reservations are booked at
    most once, at full price, with positive projected net value.
  - Unused fundable capacity is flagged.

Verdict per case: FAIL if a hard check fails, WARN if only soft findings, otherwise PASS.

The evaluator was itself checked in two ways:
- On the 37 worked sample plans it finds no hard failures.
- Five deliberately broken plans are all failed: over an ad limit, a post-cutoff citation, funding an ad that misses
  its limit, an unreconciled budget, and a wrong metric (`tests/test_evaluator.py`).
- It also caught a real agent bug: before the signed-contribution fix, 16 net-value plans failed (METRICS on all 16,
  OBJECTIVE on 8). The fixed run has 0 failures.

## Cost and nondeterminism

- The submitted run used `claude -p` on a Claude subscription. Token counts and the CLI's list-price cost estimates
  are in `evaluation/usage_report.md`. No API key is used anywhere.
- All numbers in `output.csv` are deterministic. Only the wording of narrative fields depends on the model. With the
  reply cache present, rerunning `python3 code/main.py` reproduces `output.csv` byte for byte at no cost. Without it
  (the cache is not shipped in `code.zip`), wording can differ, but validation keeps IDs, asks and tests consistent.
- Known limits:
  - Images and video frames are not inspected. Creative ideas use ad copy, the A/B test descriptions and video-segment
    metrics.
  - Asks are extracted with a verb heuristic.

## Layout

```
code/
  main.py                 entry point (agent run)
  agent/llm.py            model backends, cache, ledger, fallback chain
  agent/metrics.py        per (ad, scope) and per A/B arm metrics
  agent/allocator.py      greedy allocation + independent plan check
  agent/plan.py           fact sheet, prompt + schema, validation, output row, trace
  common/                 config (schema), data loading and cutoff rules, logger
  evaluation/main.py      evaluator  -> evaluation.md / evaluation.json
  evaluation/usage.py     usage report -> usage_report.md
  tools/                  compare_samples.py, package.py (builds code.zip / chat_transcript.zip)
  tests/                  cutoff rules, engine vs worked plans, LLM layer, evaluator
  runs/final-500-v2/      scored run: traces/, llm_calls.jsonl, run.json
```
