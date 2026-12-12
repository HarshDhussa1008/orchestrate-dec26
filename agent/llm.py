"""Model access behind one interface, with no API keys.

Backends (chosen by ORCH_LLM, a comma-separated fallback chain; default "claude-cli,ollama"):
  claude-cli  `claude -p` headless (uses the local Claude Code login; no API key)
  ollama      local Ollama server (OLLAMA_HOST, default http://localhost:11434)
  offline     no model: returns data=None so the agent falls back to its
              deterministic template. Tests only; a scored run must not use it.

Every backend is wrapped by:
  CachedBackend   replays identical requests from code/cache/llm/ (reproducibility,
                  cost), keyed on backend + model + prompt + schema.
  UsageLedger     appends each call (tokens, cost, latency, cache hit) to a JSONL
                  trace; evaluation/usage_report.md is generated from it.

Boundary: the model never decides a number that is written to output.csv.
Allocations, eligibility, limits and metric values are computed deterministically;
the model chooses among pre-validated options and writes the narrative fields,
and the caller validates what comes back (see agent.validate).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

from common.log import CODE_ROOT, get_logger

log = get_logger("llm")
CACHE_DIR = Path(os.environ.get("ORCH_LLM_CACHE", CODE_ROOT / "cache" / "llm"))


class LLMError(RuntimeError):
    pass


@dataclass(frozen=True)
class LLMRequest:
    system: str
    prompt: str
    schema: dict | None = None      # JSON Schema the reply must follow
    purpose: str = "plan"           # label for the trace, e.g. "plan", "creative"
    case_id: str | None = None


@dataclass
class LLMResponse:
    text: str
    data: dict | list | None        # parsed JSON when a schema was given
    provider: str
    model: str
    input_tokens: int = 0           # uncached input
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float | None = None   # None when the provider reports no cost (Ollama)
    latency_ms: int = 0
    cache_hit: bool = False         # served from our on-disk cache, no model call made
    meta: dict = field(default_factory=dict)


class LLMBackend(Protocol):
    name: str
    model: str

    def available(self) -> bool: ...
    def complete(self, req: LLMRequest) -> LLMResponse: ...


def parse_json(text: str) -> dict | list:
    """Parse a JSON reply, tolerating ```json fences and leading prose."""
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        start = min((i for i in (t.find("{"), t.find("[")) if i >= 0), default=-1)
        if start < 0:
            raise LLMError(f"reply is not JSON: {text[:200]!r}")
        return json.loads(t[start:])


# ---------------- claude -p ----------------

class ClaudeCLIBackend:
    """Headless Claude Code. One subprocess per call; tools disabled; no session saved.

    Isolation: runs in an empty temp dir with --setting-sources project and
    --strict-mcp-config, so the caller's hooks, MCP servers and CLAUDE.md files
    don't load. (--bare would be stricter but requires an API key.)
    """
    name = "claude-cli"

    def __init__(self, model: str | None = None, binary: str = "claude", timeout_s: int = 300):
        self.model = model or os.environ.get("ORCH_CLAUDE_MODEL", "sonnet")
        self.binary = binary
        self.timeout_s = timeout_s

    def available(self) -> bool:
        return shutil.which(self.binary) is not None

    def complete(self, req: LLMRequest) -> LLMResponse:
        args = [self.binary, "-p", "--output-format", "json", "--tools", "",
                "--no-session-persistence", "--strict-mcp-config", "--setting-sources", "project",
                "--model", self.model, "--system-prompt", req.system]
        if req.schema:
            args += ["--json-schema", json.dumps(req.schema, separators=(",", ":"))]
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="orch-llm-") as cwd:
            try:
                p = subprocess.run(args, input=req.prompt, capture_output=True, text=True,
                                   timeout=self.timeout_s, cwd=cwd)
            except subprocess.TimeoutExpired as e:
                raise LLMError(f"claude -p timed out after {self.timeout_s}s") from e
        ms = int((time.monotonic() - t0) * 1000)
        try:
            out = json.loads(p.stdout)
        except json.JSONDecodeError as e:
            raise LLMError(f"claude -p exit {p.returncode}: {(p.stderr or p.stdout)[:300]}") from e
        if out.get("is_error") or out.get("subtype") != "success":
            raise LLMError(f"claude -p error: {out.get('subtype')} {str(out.get('result'))[:300]}")
        text = out.get("result") or ""
        data = out.get("structured_output")
        if data is None and req.schema:
            data = parse_json(text)
        # modelUsage is keyed by the resolved model id (e.g. "claude-sonnet-5-5").
        mu = out.get("modelUsage") or {}
        model_id = next(iter(mu), self.model)
        m = mu.get(model_id, {})
        u = out.get("usage") or {}
        return LLMResponse(
            text=text, data=data, provider="anthropic (claude -p)", model=model_id,
            input_tokens=m.get("inputTokens", u.get("input_tokens", 0)),
            output_tokens=m.get("outputTokens", u.get("output_tokens", 0)),
            cache_read_tokens=m.get("cacheReadInputTokens", u.get("cache_read_input_tokens", 0)),
            cache_write_tokens=m.get("cacheCreationInputTokens", u.get("cache_creation_input_tokens", 0)),
            cost_usd=out.get("total_cost_usd", m.get("costUSD")), latency_ms=ms,
            meta={"num_turns": out.get("num_turns"), "stop_reason": out.get("stop_reason")},
        )


# ---------------- Ollama ----------------

class OllamaBackend:
    """Local Ollama via its HTTP API (stdlib only). temperature 0 and a fixed seed for repeatability."""
    name = "ollama"

    def __init__(self, model: str | None = None, host: str | None = None, timeout_s: int = 600):
        self.model = model or os.environ.get("ORCH_OLLAMA_MODEL", "qwen2.5:14b-instruct")
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.timeout_s = timeout_s

    def _post(self, path: str, body: dict | None, timeout: float) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        r = urllib.request.Request(self.host + path, data=data,
                                   headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return json.loads(resp.read())

    def available(self) -> bool:
        try:
            tags = self._post("/api/tags", None, timeout=3)
        except (urllib.error.URLError, OSError, ValueError):
            return False
        names = {m.get("name") for m in tags.get("models", [])}
        if self.model not in names:
            log.warning("Ollama is up but model %s is not pulled (have: %s)", self.model, sorted(names))
            return False
        return True

    def complete(self, req: LLMRequest) -> LLMResponse:
        body = {"model": self.model, "stream": False,
                "messages": [{"role": "system", "content": req.system},
                             {"role": "user", "content": req.prompt}],
                "options": {"temperature": 0, "seed": 7}}
        if req.schema:
            body["format"] = req.schema          # Ollama's structured-output mode
        t0 = time.monotonic()
        try:
            out = self._post("/api/chat", body, timeout=self.timeout_s)
        except (urllib.error.URLError, OSError) as e:
            raise LLMError(f"ollama: {e}") from e
        text = out.get("message", {}).get("content", "")
        return LLMResponse(
            text=text, data=parse_json(text) if req.schema else None,
            provider="ollama (local)", model=self.model,
            input_tokens=out.get("prompt_eval_count", 0), output_tokens=out.get("eval_count", 0),
            cost_usd=0.0, latency_ms=int((time.monotonic() - t0) * 1000),
        )


# ---------------- offline ----------------

class OfflineBackend:
    """No model. data=None tells the agent to use its deterministic template text."""
    name = "offline"
    model = "none"

    def available(self) -> bool:
        return True

    def complete(self, req: LLMRequest) -> LLMResponse:
        return LLMResponse(text="", data=None, provider="none", model="none")


# ---------------- wrappers ----------------

class CachedBackend:
    def __init__(self, inner: LLMBackend, cache_dir: Path = CACHE_DIR, enabled: bool = True):
        self.inner, self.cache_dir, self.enabled = inner, cache_dir, enabled
        self.name, self.model = inner.name, inner.model

    def available(self) -> bool:
        return self.inner.available()

    def key(self, req: LLMRequest) -> str:
        blob = json.dumps([self.inner.name, self.inner.model, req.system, req.prompt, req.schema],
                          sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()

    def complete(self, req: LLMRequest) -> LLMResponse:
        path = self.cache_dir / f"{self.key(req)}.json"
        if self.enabled and path.exists():
            resp = LLMResponse(**json.loads(path.read_text(encoding="utf-8")))
            resp.cache_hit = True
            return resp
        resp = self.inner.complete(req)
        if self.enabled and resp.provider != "none":
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(asdict(resp), ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
        return resp


class UsageLedger:
    """Append-only JSONL of every model call in a run; the source for usage_report.md."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, req: LLMRequest, resp: LLMResponse | None, error: str | None = None,
               attempt_backend: str | None = None) -> None:
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "case_id": req.case_id,
               "purpose": req.purpose, "backend": attempt_backend, "error": error}
        if resp is not None:
            row.update({k: v for k, v in asdict(resp).items() if k not in ("text", "data")})
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


class FallbackChain:
    """Try each available backend in order; log every attempt; raise only if all fail."""

    def __init__(self, backends: list[LLMBackend], ledger: UsageLedger | None = None):
        self.backends = backends
        self.ledger = ledger
        self._avail: dict[str, bool] = {}

    def _is_available(self, b: LLMBackend) -> bool:
        if b.name not in self._avail:
            self._avail[b.name] = b.available()
            log.info("backend %s (%s): %s", b.name, b.model, "available" if self._avail[b.name] else "unavailable")
        return self._avail[b.name]

    @property
    def active(self) -> list[str]:
        return [f"{b.name}:{b.model}" for b in self.backends if self._is_available(b)]

    def complete(self, req: LLMRequest, retries: int = 1) -> LLMResponse:
        errors = []
        for b in self.backends:
            if not self._is_available(b):
                continue
            for attempt in range(retries + 1):
                try:
                    resp = b.complete(req)
                    if self.ledger:
                        self.ledger.record(req, resp, attempt_backend=b.name)
                    return resp
                except (LLMError, json.JSONDecodeError) as e:
                    errors.append(f"{b.name}#{attempt}: {e}")
                    log.warning("case %s: %s attempt %d failed: %s", req.case_id, b.name, attempt, e)
                    if self.ledger:
                        self.ledger.record(req, None, error=str(e), attempt_backend=b.name)
        raise LLMError("all backends failed: " + " | ".join(errors) if errors else "no backend available")


def build_chain(spec: str | None = None, ledger: UsageLedger | None = None,
                use_cache: bool = True) -> FallbackChain:
    """spec like "claude-cli,ollama" (default from ORCH_LLM)."""
    spec = spec or os.environ.get("ORCH_LLM", "claude-cli,ollama")
    makers = {"claude-cli": ClaudeCLIBackend, "ollama": OllamaBackend, "offline": OfflineBackend}
    backends: list[LLMBackend] = []
    for name in [s.strip() for s in spec.split(",") if s.strip()]:
        if name not in makers:
            raise ValueError(f"unknown backend {name!r}; choose from {sorted(makers)}")
        b = makers[name]()
        backends.append(CachedBackend(b, enabled=use_cache) if name != "offline" else b)
    if any(b.name == "offline" for b in backends):
        log.warning("offline backend in chain: plans may use template text with no model in the loop")
    return FallbackChain(backends, ledger)
