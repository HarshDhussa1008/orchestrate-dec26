# Token usage and cost report

Run: `code/runs/final-500-v2` (the run that produced the submitted `output.csv`) · requests: **500** · prompt version `plan-v3.3` · backends configured: claude-cli:sonnet

## Providers and models

- **anthropic (claude -p)**, model `claude-sonnet-5-5`

All per-request averages divide by the number of requests in the run (500). Input tokens include the fixed prompt that `claude -p` adds to every call, as reported by the CLI.

## Model calls made during this run

| Model | Calls | Input tokens (uncached / cache write / cache read) | Output tokens | Total tokens | Tokens per request | Est. cost (list price) | Est. cost per request |
| --- | --- | --- | --- | --- | --- | --- | --- |
| claude-sonnet-5-5 | 18 | 135,417 (36 / 91,119 / 44,262) | 8,188 | 143,605 | 287 | $0.45 | $0.0009 |
| **Total** | 18 | 135,417 (36 / 91,119 / 44,262) | 8,188 | 143,605 | 287 | $0.45 | $0.0009 |

## Replies replayed from the on-disk cache

These requests had byte-identical prompts in an earlier run of the same prompt version (the 20-request pilot, a full run stopped at 60/500 for a retrieval fix, a full run cut short by the plan's usage limit, or the full run before the signed-contribution fix); the reply was replayed with no model call. Their tokens were spent in those runs and are listed so that the total behind the submitted plans is complete.

Not included: development calls under earlier prompt versions (pilots plan-v1 to plan-v3.2, $2.96 at list price) and calls that failed outright when the usage limit was hit (no tokens returned). Across every run of the project, new model calls total $22.26 at list price: pilots $2.96, the limit-hit run $13.22 (its replies are reused above), the first complete run $5.63 and this run $0.45.

| Model | Calls | Input tokens (uncached / cache write / cache read) | Output tokens | Total tokens | Tokens per request | Est. cost (list price) | Est. cost per request |
| --- | --- | --- | --- | --- | --- | --- | --- |
| claude-sonnet-5-5 | 581 | 4,526,947 (1,182 / 3,028,465 / 1,497,300) | 604,394 | 5,131,341 | 10,263 | $18.31 | $0.0366 |
| **Total** | 581 | 4,526,947 (1,182 / 3,028,465 / 1,497,300) | 604,394 | 5,131,341 | 10,263 | $18.31 | $0.0366 |

## Overall (made + replayed)

| Model | Calls | Input tokens (uncached / cache write / cache read) | Output tokens | Total tokens | Tokens per request | Est. cost (list price) | Est. cost per request |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **All models** | 599 | 4,662,364 (1,218 / 3,119,584 / 1,541,562) | 612,582 | 5,274,946 | 10,550 | $18.76 | $0.0375 |

## Cost basis

- No API key was used. The model step ran through `claude -p` (Claude Code in headless mode) signed in with the participant's Claude subscription (`authMethod: oauth_token`). Usage counts toward that plan's limits.
- The dollar figures are the CLI's own `total_cost_usd` estimates at API **list prices** (`costBasis: "list"`), an equivalent cost for comparison rather than an amount billed.
- The local Ollama fallback was configured but not needed in this run; it has no per-token cost.

## Reproducibility

- Allocations, eligibility, limits, metrics and test arithmetic are deterministic code; rerunning gives identical values.
- Narrative fields come from the model. With the cache in `code/cache/llm/` present, a rerun replays every reply and reproduces `output.csv` byte for byte at zero cost. Without it, wording can differ between runs; validation keeps IDs and asked items consistent.
