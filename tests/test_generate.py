"""Generation client: request bodies, caching, retries and failure handling."""
import json

import pytest

from salt68 import generate as gen
from salt68.data import Item
from salt68.generate import Generator, ModelConfig

ITEM = Item(0, "eng", "lug", "Good morning", "Wasuze otya nno")


def reply(text, finish="stop", **usage):
    return {"choices": [{"message": {"content": text}, "finish_reason": finish}],
            "usage": usage}


@pytest.fixture
def make(monkeypatch, tmp_path):
    monkeypatch.setenv("KEY", "secret")
    calls = []

    def factory(responses, **cfg):
        queue = list(responses)

        def fake_post(url, headers, body, timeout):
            calls.append(body)
            return queue.pop(0)

        monkeypatch.setattr(gen, "_post", fake_post)
        monkeypatch.setattr(gen.time, "sleep", lambda s: None)
        config = ModelConfig(name="m", model="org/m", api_key_env="KEY", **cfg)
        return Generator(config, tmp_path / "m"), calls

    return factory


def test_openrouter_body_requests_reasoning_and_usage():
    body = ModelConfig(name="m", model="org/m").body([{"role": "user", "content": "x"}])
    assert body["reasoning"] == {"effort": "high"}
    assert body["usage"] == {"include": True}
    assert body["max_tokens"] == 32000
    assert "temperature" not in body


def test_other_endpoint_uses_reasoning_effort_field():
    cfg = ModelConfig(name="m", model="m", base_url="http://localhost:8000/v1",
                      reasoning_effort="xhigh", temperature=0.6)
    body = cfg.body([])
    assert body["reasoning_effort"] == "xhigh" and body["temperature"] == 0.6
    assert "reasoning" not in body and "usage" not in body


def test_success_is_cached_and_counted(make):
    g, calls = make([(200, reply("Wasuze otya", completion_tokens=900,
                                 completion_tokens_details={"reasoning_tokens": 880},
                                 cost=0.01))])
    first = g.translate(ITEM)
    second = g.translate(ITEM)  # served from cache: no second POST
    assert first["prediction"] == second["prediction"] == "Wasuze otya"
    assert len(calls) == 1
    u = g.usage.to_dict()
    assert (u["cached"], u["reasoning_tokens"], u["cost_usd"]) == (1, 880, 0.01)
    # the system prompt is sent, the key is not stored
    assert calls[0]["messages"][0]["role"] == "system"
    assert "secret" not in g.cache.path.read_text()


def test_retries_transient_errors(make):
    g, calls = make([(429, "slow down"), (200, reply("", finish="error")),
                     (200, reply("Wasuze otya"))])
    assert g.translate(ITEM)["prediction"] == "Wasuze otya"
    assert len(calls) == 3 and g.usage.retries == 2


def test_permanent_failure_is_not_cached(make):
    g, calls = make([(401, {"error": "bad key"}), (200, reply("Wasuze otya"))])
    assert g.translate(ITEM)["prediction"] is None
    assert g.usage.errors == 1
    assert g.translate(ITEM)["prediction"] == "Wasuze otya"  # a rerun retries it


def test_length_stop_is_kept_and_counted(make):
    g, _ = make([(200, reply("", finish="length"))])
    record = g.translate(ITEM)
    assert record["prediction"] == "" and record["finish_reason"] == "length"
    assert g.usage.length_stops == 1 and g.usage.empty == 1


def test_cache_survives_truncated_last_line(make, tmp_path):
    g, _ = make([(200, reply("Wasuze otya"))])
    g.translate(ITEM)
    path = g.cache.path
    path.write_text(path.read_text() + '{"key": "trunc')
    cache = gen.Cache(path)
    assert len(cache._rows) == 1
    assert path.read_text().endswith("\n")
