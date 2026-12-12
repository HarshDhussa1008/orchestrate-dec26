# Are the Campaigns Working? (solution)

Work in progress. Setup, run commands and design notes will be completed before submission.

## Model access (no API keys)
The competition provides no model access, and this solution uses no API keys. The model step sits behind one
interface (`agent/llm.py`), with a fallback chain chosen by `ORCH_LLM` (default `claude-cli,ollama`):

| Backend | How it runs | Config |
| --- | --- | --- |
| `claude-cli` | `claude -p` headless, using your local Claude Code login. Tools are disabled, no session is saved, and it runs isolated from your hooks and MCP servers. | `ORCH_CLAUDE_MODEL` (default `sonnet`) |
| `ollama` | Local Ollama HTTP API, temperature 0, fixed seed | `OLLAMA_HOST`, `ORCH_OLLAMA_MODEL` (default `qwen2.5:14b-instruct`) |
| `offline` | No model; deterministic template text. For tests only. | |

Replies are cached in `cache/llm/` (keyed on backend, model, prompt and schema), so a rerun replays identically
at no cost. Every call, including failed attempts and cache hits, is traced to a JSONL ledger that
`evaluation/usage_report.md` is generated from.

**What the model does and does not decide:** allocations, eligibility, spend limits, budget reconciliation,
metric values and the secondary-limit check are deterministic code. The model ranks options that code has
already proven feasible, and writes the narrative fields. Its reply is validated, and IDs or numbers that are
not in the evidence are rejected.

## Tests
`python3 -m pytest -q tests`
