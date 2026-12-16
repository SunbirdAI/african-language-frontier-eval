"""The translation request sent to a model, and cleanup of its reply."""

from __future__ import annotations

import re

SYSTEM_PROMPT = (
    "You are a professional translator for African languages. "
    "Return only the translation, with no quotes, notes or extra text."
)


def instruction(source_text: str, source_name: str, target_name: str) -> str:
    return f"Translate from {source_name} to {target_name}: {source_text}"


def build_messages(
    source_text: str,
    source_name: str,
    target_name: str,
    system_prompt: str | None = SYSTEM_PROMPT,
) -> list[dict]:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append(
        {"role": "user", "content": instruction(source_text, source_name, target_name)}
    )
    return messages


_PREFIXES = [
    re.compile(p, re.IGNORECASE)
    for p in (r"^translation[:\s]*", r"^answer[:\s]*", r"^output[:\s]*")
]
_FINAL = re.compile(r"<\|final\|>(.*?)(?:<\|endoftext\|>|$)", re.DOTALL)


def clean_output(text: str | None) -> str:
    """Strip reasoning and boilerplate from a model reply.

    * Keep only what follows the last ``</think>``. A reply with an unclosed
      ``<think>`` (a trace cut off by the token limit) is left as it is and
      scores badly, rather than being silently hidden.
    * Take the ``<|final|>`` channel of GPT-OSS-style output.
    * Drop a leading ``Translation:`` / ``Answer:`` / ``Output:`` label.

    ``salt68 score`` runs this once on every prediction, so prediction files
    should hold the model's raw reply, whatever produced them.
    """
    if not text:
        return ""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    final = _FINAL.search(text)
    if final:
        text = final.group(1)
    text = text.strip()
    for prefix in _PREFIXES:
        text = prefix.sub("", text)
    return text.strip()
