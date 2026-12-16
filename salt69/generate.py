"""Generate translations with any OpenAI-compatible chat completions endpoint.

Works with OpenRouter (the default), OpenAI, vLLM / SGLang servers, and other
providers that serve ``/chat/completions``.

Protocol: best effort. The aim is the best accuracy each model can reach, so
reasoning is left on at the highest effort the model offers and the token
budget is large. A reply stopped by the token limit is kept as it is (usually
empty or a partial trace) and scores badly; ``run.json`` counts them.

Every response is cached under ``runs/<name>/cache.jsonl``, keyed by the full
request, so an interrupted or partly failed run resumes where it stopped and
only failed requests are sent again. The API key is read from the environment
and is never written to disk.

Outputs in ``runs/<name>/``:

* ``predictions.jsonl``: ``{src_lang, tgt_lang, row, prediction, finish_reason}``
  per item; ``prediction`` is the raw reply (``null`` if the request failed).
  No source or reference text, since SALT-69 is gated.
* ``run.json``: settings, token usage, cost and failure counts.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from salt69.data import REVISION, Item, build_items, load_rows
from salt69.languages import name
from salt69.prompt import SYSTEM_PROMPT, build_messages

OPENROUTER = "https://openrouter.ai/api/v1"
RETRY_STATUSES = {408, 409, 425, 429, 500, 502, 503, 504, 529}
MAX_ATTEMPTS = 8
# More failures than this, after retries, stops the run with an error: a dead
# key or an exhausted quota must not look like a weak model.
MAX_ERROR_RATE = 0.01


@dataclass
class ModelConfig:
    name: str  # results name, e.g. "gpt-5.5-high"
    model: str  # provider model id, e.g. "openai/gpt-5.5"
    base_url: str = OPENROUTER
    api_key_env: str = "OPENROUTER_API_KEY"
    reasoning_effort: str | None = "high"  # None: send nothing, provider default
    max_tokens: int = 32000
    temperature: float | None = None  # None: provider default
    system_prompt: str | None = SYSTEM_PROMPT
    extra_body: dict = field(default_factory=dict)
    concurrency: int = 16
    timeout: float = 600.0

    @property
    def is_openrouter(self) -> bool:
        return "openrouter.ai" in self.base_url

    def body(self, messages: list[dict]) -> dict:
        body: dict = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
        }
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.reasoning_effort:
            if self.is_openrouter:
                body["reasoning"] = {"effort": self.reasoning_effort}
            else:
                body["reasoning_effort"] = self.reasoning_effort
        if self.is_openrouter:
            body["usage"] = {"include": True}  # report cost per request
        body.update(self.extra_body)
        return body


@dataclass
class Usage:
    requests: int = 0
    cached: int = 0
    retries: int = 0
    errors: int = 0
    length_stops: int = 0
    content_filter: int = 0
    empty: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, **counts) -> None:
        with self._lock:
            for key, value in counts.items():
                setattr(self, key, getattr(self, key) + value)

    def to_dict(self) -> dict:
        return {
            k: round(v, 4) if isinstance(v, float) else v
            for k, v in self.__dict__.items()
            if not k.startswith("_")
        }


class Cache:
    """Append-only JSONL of ``{"key", "response"}``; safe across threads."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._rows: dict[str, dict] = {}
        if path.exists():
            text = path.read_text(encoding="utf-8")
            if text and not text.endswith("\n"):  # killed mid-write
                text = text[: text.rfind("\n") + 1]
                path.write_text(text, encoding="utf-8")
            for line in text.splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._rows[row["key"]] = row["response"]

    @staticmethod
    def key(body: dict) -> str:
        blob = json.dumps(body, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()

    def get(self, key: str) -> dict | None:
        return self._rows.get(key)

    def put(self, key: str, response: dict) -> None:
        line = json.dumps({"key": key, "response": response}, ensure_ascii=False)
        with self._lock:
            self._rows[key] = response
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")


def _post(url: str, headers: dict, body: dict, timeout: float):
    """One HTTP call; tests replace it."""
    import requests

    response = requests.post(url, headers=headers, json=body, timeout=timeout)
    try:
        return response.status_code, response.json()
    except ValueError:
        return response.status_code, response.text


def _reply(payload: dict) -> tuple[str, str]:
    choice = payload["choices"][0]
    content = (choice.get("message") or {}).get("content") or ""
    if isinstance(content, list):  # content parts
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content, choice.get("finish_reason") or ""


def _count_usage(usage: Usage, payload: dict) -> None:
    u = payload.get("usage") or {}
    details = u.get("completion_tokens_details") or {}
    usage.add(
        prompt_tokens=int(u.get("prompt_tokens") or 0),
        completion_tokens=int(u.get("completion_tokens") or 0),
        reasoning_tokens=int(details.get("reasoning_tokens") or 0),
        cost_usd=float(u.get("cost") or 0.0),
    )


class Generator:
    def __init__(self, cfg: ModelConfig, run_dir: Path) -> None:
        api_key = os.environ.get(cfg.api_key_env)
        if not api_key:
            raise SystemExit(f"{cfg.api_key_env} is not set")
        self.cfg = cfg
        self.url = cfg.base_url.rstrip("/") + "/chat/completions"
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        run_dir.mkdir(parents=True, exist_ok=True)
        self.cache = Cache(run_dir / "cache.jsonl")
        self.usage = Usage()

    def _fetch(self, body: dict) -> dict | None:
        key = self.cache.key(body)
        cached = self.cache.get(key)
        if cached is not None:
            self.usage.add(cached=1)
            return cached
        for attempt in range(MAX_ATTEMPTS):
            try:
                status, payload = _post(self.url, self.headers, body, self.cfg.timeout)
            except Exception as error:  # timeouts, connection resets
                status, payload = 599, str(error)[:300]
            self.usage.add(requests=1)
            ok = status == 200 and isinstance(payload, dict) and payload.get("choices")
            finish = payload["choices"][0].get("finish_reason") if ok else None
            if ok and finish != "error":
                self.cache.put(key, payload)
                _count_usage(self.usage, payload)
                return payload
            if not (finish == "error" or status in RETRY_STATUSES or status == 599):
                print(f"[{self.cfg.name}] HTTP {status}: {str(payload)[:300]}",
                      file=sys.stderr)
                return None
            self.usage.add(retries=1)
            time.sleep(min(60.0, 2.0**attempt))
        return None

    def translate(self, item: Item) -> dict:
        messages = build_messages(
            item.source, name(item.src_lang), name(item.tgt_lang),
            self.cfg.system_prompt,
        )
        payload = self._fetch(self.cfg.body(messages))
        record = {"src_lang": item.src_lang, "tgt_lang": item.tgt_lang, "row": item.row}
        if payload is None:
            self.usage.add(errors=1)
            return {**record, "prediction": None, "finish_reason": "request_failed"}
        text, finish = _reply(payload)
        if finish == "length":
            self.usage.add(length_stops=1)
        elif finish == "content_filter":
            self.usage.add(content_filter=1)
        if not text.strip():
            self.usage.add(empty=1)
        return {**record, "prediction": text, "finish_reason": finish}

    def run(self, items: list[Item]) -> list[dict]:
        done = 0
        results: list[dict] = []
        started = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(self.cfg.concurrency) as pool:
            for record in pool.map(self.translate, items):
                results.append(record)
                done += 1
                if done % 200 == 0 or done == len(items):
                    u = self.usage
                    print(
                        f"[{self.cfg.name}] {done}/{len(items)}  "
                        f"{time.monotonic() - started:.0f}s  errors={u.errors}  "
                        f"length={u.length_stops}  ${u.cost_usd:.2f}",
                        file=sys.stderr,
                    )
        return results


def generate(
    cfg: ModelConfig,
    out_dir: Path,
    languages: list[str] | None = None,
    limit: int | None = None,
    revision: str = REVISION,
) -> Path:
    run_dir = out_dir / cfg.name
    rows = load_rows(revision)
    items = build_items(rows, languages, limit)
    full = len(build_items(rows, languages))
    gen = Generator(cfg, run_dir)
    started = time.monotonic()
    records = gen.run(items)

    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    usage = gen.usage.to_dict()
    sent = max(len(items) - usage["cached"], 1)  # requests answered this run
    summary = {
        "name": cfg.name,
        "model": cfg.model,
        "base_url": cfg.base_url,
        "reasoning_effort": cfg.reasoning_effort,
        "max_tokens": cfg.max_tokens,
        "temperature": cfg.temperature,
        "system_prompt": cfg.system_prompt,
        "extra_body": cfg.extra_body,
        "dataset_revision": revision,
        "languages": languages or "all",
        "limit": limit,
        "items": len(items),
        "elapsed_seconds": round(time.monotonic() - started, 1),
        "usage": usage,
        "per_item_mean": {
            k: round(usage[k] / sent, 1)
            for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens")
        },
    }
    if usage["cached"] == 0 and usage["cost_usd"]:
        summary["estimated_full_run_cost_usd"] = round(
            usage["cost_usd"] * full / len(items), 2
        )
    (run_dir / "run.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["usage"], indent=2), file=sys.stderr)

    if items and usage["errors"] / len(items) > MAX_ERROR_RATE:
        raise SystemExit(
            f"{usage['errors']} of {len(items)} requests failed after retries. "
            "Check the key, quota and model id, then rerun: cached replies are reused."
        )
    return run_dir / "predictions.jsonl"
