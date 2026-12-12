"""LLM layer tests with fake backends: no model calls, no cost."""
import json

import pytest

from agent.llm import (CachedBackend, FallbackChain, LLMError, LLMRequest, LLMResponse,
                       OfflineBackend, UsageLedger, build_chain, parse_json)


class Fake:
    def __init__(self, name, reply=None, fail=0, up=True):
        self.name, self.model, self.reply, self.fail, self.up, self.calls = name, "m", reply, fail, up, 0

    def available(self):
        return self.up

    def complete(self, req):
        self.calls += 1
        if self.calls <= self.fail:
            raise LLMError("boom")
        return LLMResponse(text=json.dumps(self.reply), data=self.reply, provider=self.name,
                           model="m", input_tokens=10, output_tokens=5, cost_usd=0.01)


REQ = LLMRequest(system="s", prompt="p", schema={"type": "object"}, case_id="case_1")


def test_parse_json_handles_fences_and_prose():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Here you go: {"a": 2}') == {"a": 2}
    with pytest.raises(LLMError):
        parse_json("no json here")


def test_fallback_skips_unavailable_and_failed_backends(tmp_path):
    ledger = UsageLedger(tmp_path / "calls.jsonl")
    down, flaky, good = Fake("a", up=False), Fake("b", fail=5), Fake("c", reply={"ok": 1})
    resp = FallbackChain([down, flaky, good], ledger).complete(REQ, retries=1)
    assert resp.data == {"ok": 1} and down.calls == 0 and flaky.calls == 2
    rows = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert [r["backend"] for r in rows] == ["b", "b", "c"]          # failures are traced too
    assert rows[-1]["input_tokens"] == 10 and rows[0]["error"] == "boom"


def test_all_backends_fail_raises():
    with pytest.raises(LLMError):
        FallbackChain([Fake("a", fail=9)]).complete(REQ, retries=0)


def test_cache_replays_identical_request_without_calling_model(tmp_path):
    inner = Fake("c", reply={"ok": 1})
    cb = CachedBackend(inner, cache_dir=tmp_path)
    first, second = cb.complete(REQ), cb.complete(REQ)
    assert inner.calls == 1 and not first.cache_hit and second.cache_hit and second.data == {"ok": 1}
    cb.complete(LLMRequest(system="s", prompt="different", case_id="case_1"))
    assert inner.calls == 2


def test_offline_returns_no_data_and_build_chain_parses_spec():
    assert OfflineBackend().complete(REQ).data is None
    chain = build_chain("offline", use_cache=False)
    assert chain.active == ["offline:none"]
    with pytest.raises(ValueError):
        build_chain("gpt-magic")
