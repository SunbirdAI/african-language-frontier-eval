# African language frontier eval

How well do current frontier models understand and write African languages?
This repository has reference code for evaluating large language models on
[SALT-68](https://huggingface.co/datasets/Sunbird/salt-68): translation between
English and 67 African languages, in both directions, 100 sentences each. The
aim is to track the frontier of African-language **understanding** (xx→eng)
and **generation** (eng→xx) in current models.

The scoring matches Sunbird AI's internal evaluation of its Sunflower models,
so results are comparable. `tests/` checks this.

SALT-68 was released as SALT-69. Ikposo was withdrawn after its translations
failed quality checks, and nothing else changed: scores on the other languages
are the same on either version.

## Setup

SALT-68 is gated. First accept its access conditions on the dataset page, then
log in:

```bash
git clone https://github.com/SunbirdAI/african-language-frontier-eval
cd african-language-frontier-eval
pip install -e '.[dev]'          # or: uv pip install -e '.[dev]'
huggingface-cli login
export OPENROUTER_API_KEY=...    # or the key for your own endpoint
```

## Quick start

```bash
# 1. Pilot run: 5 rows per language (670 requests). Check cost and output.
salt68 generate --model anthropic/claude-opus-5.5 --name claude-opus-5.5 --limit 5
cat runs/claude-opus-5.5/run.json        # tokens, cost, estimated_full_run_cost_usd

# 2. Full run: 13,400 requests. Cached replies from the pilot are reused.
salt68 generate --model anthropic/claude-opus-5.5 --name claude-opus-5.5

# 3. Score it. This writes results/claude-opus-5.5.json and runs/<name>/per_language.csv.
salt68 score runs/claude-opus-5.5/predictions.jsonl

# 4. Compare every model scored so far.
salt68 leaderboard --out LEADERBOARD.md --per-language per_language.csv
```

To run many models, copy `models.example.yaml` to `models.yaml` and use
`salt68 generate --config models.yaml --all` (or `--name NAME`, repeatable).

## Protocol

| | |
|---|---|
| Data | `Sunbird/salt-68`, config `sunflower`, split `test`, pinned to revision `31b8217f` |
| Languages | 67 African languages. The dataset's 68th language, French, is excluded |
| Items | 100 rows × 2 directions × 67 languages = 13,400 requests per model |
| System prompt | `You are a professional translator for African languages. Return only the translation, with no quotes, notes or extra text.` |
| User prompt | `Translate from {source} to {target}: {text}` |
| Decoding | **Best effort**: reasoning on, at the highest effort the model offers (`high` by default, `xhigh`/`max` where supported); `max_tokens` 32,000; provider-default temperature |
| Cleanup | Keep only the text after the last `</think>`, take a `<\|final\|>` channel, and drop a leading `Translation:` / `Answer:` / `Output:` |
| Metric | chrF (sacrebleu `CHRF()`, chrF2) per sentence after Whisper's `BasicTextNormalizer`, averaged over sentences. BLEU (`effective_order=True`) is also reported |

The aim is the best accuracy each model can reach, so token budgets are not
used to limit reasoning. Record the reasoning effort with each result: it is
part of the result.

### Reported numbers

All scores are chrF on a 0–100 scale, averaged over languages.

| Field | Meaning |
|---|---|
| `aggregate.all.chrf_x2e` | **Headline: understanding.** Mean xx→eng over 67 languages |
| `aggregate.all.chrf_e2x` | **Generation.** Mean eng→xx over 67 languages |
| `aggregate.all.chrf` | Mean of the two |
| `aggregate.salt31` / `aggregate.new` | The 33 SALT-31 languages (mostly Ugandan) and the 34 added in SALT-68 |
| `aggregate.all_shared79` | Only the 79 rows translated into every language: like-for-like across languages |
| `per_language` | Per language and direction, with name, family and group; `empty_*` counts empty replies |

## Evaluating a new model

There are three ways, depending on where the model runs:

1. **Any model on OpenRouter.** Add an entry to `models.yaml`. Check the
   model's OpenRouter page for its supported reasoning efforts. OpenRouter maps
   `reasoning.effort` to each provider's own setting.
2. **Your own endpoint** (OpenAI, a vLLM/SGLang server, another
   OpenAI-compatible API). Set `base_url` and `api_key_env`. Outside
   OpenRouter, the effort is sent as `reasoning_effort`. Set it to `null` for
   servers that don't accept it, and put anything else the server needs in
   `extra_body`. For vLLM, start the server with the model's
   `--reasoning-parser` so reasoning is kept out of the reply, or rely on the
   `</think>` cleanup.
3. **Any other pipeline** (provider batch APIs, local `transformers`,
   notebooks). Export the requests and write the replies back in the same
   format:

   ```bash
   salt68 prompts --out prompts.jsonl
   # {"id": "eng-lug-12", "messages": [{"role": "system", ...}, {"role": "user", ...}]}
   # ... run them however you like, then write predictions.jsonl with one line per id:
   # {"id": "eng-lug-12", "prediction": "<raw model reply>"}
   salt68 score runs/my-model/predictions.jsonl
   ```

   Batch APIs are usually about half price, which matters for expensive
   models (see costs below).

`salt68 score` loads the references itself and joins predictions on
`(src_lang, tgt_lang, row)` (or `id`). It refuses to score an incomplete set
unless you pass `--allow-partial`, and partial results never go into
`results/`. A `null` prediction counts as missing, so failed requests are
retried on a rerun. An empty reply counts as a real reply and scores 0.

## Cost

Prompts and answers are short: about 1.0M input and 0.4M answer tokens per
model, measured with a Qwen tokenizer. Almost all of the cost is reasoning
tokens. Estimates per model for a full run, at OpenRouter list prices on
2026-12-16:

| Model | $/M in / out | No reasoning | 2k reasoning tokens / request | 8k / request (worst case) |
|---|---|---:|---:|---:|
| GPT-5.5 Pro | 30 / 180 | $103 | $4,900 | $19,400 |
| Claude Fable 5.2 | 8 / 40 | $24 | $1,100 | $4,300 |
| GPT-5.5 | 5 / 30 | $17 | $820 | $3,200 |
| Claude Opus 5.5 | 4 / 20 | $12 | $550 | $2,200 |
| Gemini 3.1 Pro (preview) | 2 / 12 | $7 | $330 | $1,300 |
| Qwen3.8 Max Prime | 4 / 12 | $9 | $330 | $1,300 |
| Claude Sonnet 5.5 | 2 / 10 | $6 | $270 | $1,100 |
| Kimi K3.1 Pro | 0.21 / 8.1 | $4 | $220 | $870 |
| Grok 4.7 | 2 / 6 | $4 | $165 | $650 |
| DeepSeek V4 Pro | 0.89 / 1.51 | $1 | $42 | $160 |

The absolute ceiling, where every request uses the full 32k budget, is 4× the
8k column. Real reasoning lengths vary a lot by model and effort, so **run the
`--limit 5` pilot first**. `run.json` then reports measured tokens per item
and `estimated_full_run_cost_usd` (on OpenRouter, from billed cost). Speed:
with long reasoning, expect hours per model at concurrency 16. Raise
`concurrency` as far as your rate limits allow.

## Caveats

- **Not corpus chrF.** These numbers are means of sentence-level chrF, not the
  corpus-level chrF on FLORES-style leaderboards, so don't compare them
  directly.
- **Floor.** Copying the source sentence unchanged scores about 14.4 chrF
  (14.7 xx→eng, 14.2 eng→xx), because of shared names, numbers and speaker
  labels like `Doctor:`. Read scores relative to that floor, not to 0.
- **Small sample.** With 100 sentences per language, per-language differences
  of a point or two are noise. The 67-language aggregates are much more
  stable.
- **The two groups don't share all sentences.** SALT-31 and new languages
  share 79 of their 100 rows. Use `all_shared79` for strict comparisons
  between groups.
- **Normaliser quirk.** The normaliser is kept identical for comparability. It
  turns combining marks that don't compose under NFKC (e.g. some tone marks)
  into spaces, which affects a few tonal languages slightly.
- **Refusals and empty replies score 0** and are counted in `empty_*` and
  `run.json`. Look at these before reading much into a low score.
- **Known data issues** (to be fixed upstream): two different English
  sentences share one translation in Kakwa (rows 22 and 24) and in Lugbara
  (rows 28 and 106).

## What is committed

Only `results/*.json`, which holds aggregate and per-language scores and
generation settings. Predictions, caches and sentence-level scores stay in
`runs/`, which is gitignored. Prediction files contain no source or reference
text.

## Citation

```bibtex
@inproceedings{nsumba-etal-2026-salt,
    title = "{SALT}-31: A Machine Translation Benchmark Dataset for 31 {U}gandan Languages",
    author = "Nsumba, Solomon and Akera, Benjamin and Ouma, Evelyn Nafula and Ssentanda, Medadi E. and
      Kawalya, Deo and Bainomugisha, Engineer and Mwebaze, Ernest Tonny and Quinn, John",
    booktitle = "Proceedings of the 7th Workshop on {A}frican Natural Language Processing ({A}frica{NLP} 2026)",
    year = "2026",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.africanlp-main.21/",
    pages = "211--216",
}
```

Code: MIT licence (see `LICENSE`).
