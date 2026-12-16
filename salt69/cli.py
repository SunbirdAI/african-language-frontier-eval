"""``salt69`` command line: generate, prompts, score, leaderboard."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import fields
from pathlib import Path

from salt69.data import REVISION, build_items, load_rows, shared_rows
from salt69.generate import ModelConfig, generate
from salt69.languages import LANGUAGES, name
from salt69.prompt import build_messages
from salt69.scoring import aggregate, score_items

PROTOCOL_VERSION = "1"


# --------------------------------------------------------------------------
# generate
# --------------------------------------------------------------------------

def _load_configs(path: Path) -> list[ModelConfig]:
    import yaml

    raw = yaml.safe_load(path.read_text())
    defaults = raw.get("defaults") or {}
    known = {f.name for f in fields(ModelConfig)}
    configs = []
    for entry in raw["models"]:
        merged = {**defaults, **entry}
        unknown = set(merged) - known
        if unknown:
            raise SystemExit(f"{path}: unknown keys {sorted(unknown)}")
        configs.append(ModelConfig(**merged))
    return configs


def cmd_generate(args) -> None:
    if args.config:
        configs = _load_configs(args.config)
        if not args.all:
            wanted = set(args.name or [])
            if not wanted:
                raise SystemExit("with --config, give --name NAME (repeatable) or --all")
            configs = [c for c in configs if c.name in wanted]
            missing = wanted - {c.name for c in configs}
            if missing:
                raise SystemExit(f"not in {args.config}: {sorted(missing)}")
    else:
        if not args.model:
            raise SystemExit("give --model (and optionally --name), or --config")
        cfg = ModelConfig(
            name=(args.name or [args.model.replace("/", "--")])[0],
            model=args.model,
        )
        for key in ("base_url", "api_key_env", "max_tokens", "temperature",
                    "concurrency", "system_prompt"):
            if getattr(args, key) is not None:
                setattr(cfg, key, getattr(args, key))
        if args.reasoning_effort is not None:
            cfg.reasoning_effort = (
                None if args.reasoning_effort == "default" else args.reasoning_effort
            )
        if args.extra_body:
            cfg.extra_body = json.loads(args.extra_body)
        configs = [cfg]

    for cfg in configs:
        path = generate(cfg, args.runs, args.languages, args.limit, args.revision)
        print(f"wrote {path}")


# --------------------------------------------------------------------------
# prompts: export every request, for batch APIs or custom pipelines
# --------------------------------------------------------------------------

def cmd_prompts(args) -> None:
    items = build_items(load_rows(args.revision), args.languages, args.limit)
    with args.out.open("w", encoding="utf-8") as handle:
        for item in items:
            record = {
                "id": f"{item.src_lang}-{item.tgt_lang}-{item.row}",
                "messages": build_messages(
                    item.source, name(item.src_lang), name(item.tgt_lang)
                ),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote {len(items)} prompts to {args.out}")


# --------------------------------------------------------------------------
# score
# --------------------------------------------------------------------------

def _read_predictions(path: Path) -> dict[tuple, str]:
    """Raw predictions keyed by (src_lang, tgt_lang, row).

    Rows give either ``src_lang``/``tgt_lang``/``row`` or an ``id`` of the form
    ``eng-lug-12`` (as written by ``salt69 prompts``). A ``null`` prediction
    counts as missing.
    """
    out: dict[tuple, str] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        if "id" in r and "row" not in r:
            src, tgt, row = r["id"].split("-")
            r.update(src_lang=src, tgt_lang=tgt, row=row)
        key = (r["src_lang"], r["tgt_lang"], int(r["row"]))
        if key in out:
            raise SystemExit(f"{path}:{n}: duplicate prediction for {key}")
        if r.get("prediction") is not None:
            out[key] = r["prediction"]
    return out


def cmd_score(args) -> None:
    run_name = args.name or args.predictions.parent.name
    rows = load_rows(args.revision)
    raw = _read_predictions(args.predictions)
    expected = build_items(rows)
    present = [item for item in expected if item.key in raw]
    unexpected = set(raw) - {item.key for item in expected}
    if unexpected:
        raise SystemExit(f"{len(unexpected)} predictions match no item, e.g. "
                         f"{sorted(unexpected)[:3]}")
    complete = len(present) == len(expected)
    if not complete and not args.allow_partial:
        raise SystemExit(
            f"{len(expected) - len(present)} of {len(expected)} items have no "
            "prediction. Rerun generation (cached replies are reused), or pass "
            "--allow-partial to score what is there."
        )

    records = score_items(present, raw)
    results = {
        "name": run_name,
        "protocol_version": PROTOCOL_VERSION,
        "dataset_revision": args.revision,
        "complete": complete,
        "n_items": len(present),
        "n_expected": len(expected),
        "n_empty": sum(1 for r in records if not r["prediction"]),
        **aggregate(records, shared_rows(rows)),
    }
    run_json = args.predictions.parent / "run.json"
    if run_json.exists():
        run = json.loads(run_json.read_text())
        results["generation"] = {
            k: run.get(k)
            for k in ("model", "base_url", "reasoning_effort", "max_tokens",
                      "temperature", "extra_body", "usage", "per_item_mean")
        }

    out_dir = args.predictions.parent
    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    with (out_dir / "per_language.csv").open("w", newline="") as handle:
        per_lang = results["per_language"]
        cols = ["lang"] + list(next(iter(per_lang.values())))
        writer = csv.DictWriter(handle, cols)
        writer.writeheader()
        for lang, entry in per_lang.items():
            writer.writerow({"lang": lang, **entry})
    if args.scored:  # sentence-level detail, for local error analysis only
        with (out_dir / "scored.jsonl").open("w", encoding="utf-8") as handle:
            for r in records:
                handle.write(json.dumps(r, ensure_ascii=False) + "\n")

    if complete:
        args.results.mkdir(parents=True, exist_ok=True)
        (args.results / f"{run_name}.json").write_text(json.dumps(results, indent=2) + "\n")
        print(f"wrote {args.results / (run_name + '.json')}")
    else:
        print("partial result: not copied to the results folder", file=sys.stderr)

    agg = results["aggregate"]
    print(f"\n{run_name}  ({len(present)}/{len(expected)} items, "
          f"{results['n_empty']} empty)")
    print(f"{'':16}{'xx→eng':>8}{'eng→xx':>8}{'both':>8}   (chrF)")
    for key, label in (("all", "All 67"), ("salt31", "SALT-31 (33)"),
                       ("new", "New (34)"), ("all_shared79", "79 shared rows")):
        a = agg[key]
        if "chrf" in a:
            print(f"{label:16}{a['chrf_x2e']:8.2f}{a['chrf_e2x']:8.2f}{a['chrf']:8.2f}")


# --------------------------------------------------------------------------
# leaderboard
# --------------------------------------------------------------------------

def cmd_leaderboard(args) -> None:
    results = []
    for path in sorted(args.results.glob("*.json")):
        r = json.loads(path.read_text())
        if r.get("complete"):
            results.append(r)
    if not results:
        raise SystemExit(f"no complete results in {args.results}")
    results.sort(key=lambda r: -r["aggregate"]["all"]["chrf_x2e"])

    lines = [
        "| Model | Reasoning | xx→eng | eng→xx | SALT-31 xx→eng | New xx→eng "
        "| 79-shared xx→eng | Empty |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        a = r["aggregate"]
        effort = (r.get("generation") or {}).get("reasoning_effort") or "default"
        lines.append(
            f"| {r['name']} | {effort} | {a['all']['chrf_x2e']:.2f} | "
            f"{a['all']['chrf_e2x']:.2f} | {a['salt31']['chrf_x2e']:.2f} | "
            f"{a['new']['chrf_x2e']:.2f} | {a['all_shared79']['chrf_x2e']:.2f} | "
            f"{r['n_empty']} |"
        )
    table = "\n".join(lines)
    print(table)
    if args.out:
        args.out.write_text(
            "Mean sentence-level chrF over 67 African languages, SALT-69 test.\n\n"
            + table + "\n"
        )

    if args.per_language:
        with args.per_language.open("w", newline="") as handle:
            writer = csv.writer(handle)
            header = ["lang", "name", "family", "group"]
            for r in results:
                header += [f"{r['name']}:x2e", f"{r['name']}:e2x"]
            writer.writerow(header)
            for lang, (lname, family, group) in LANGUAGES.items():
                row = [lang, lname, family, group]
                for r in results:
                    e = r["per_language"].get(lang, {})
                    row += [e.get("chrf_x2e", ""), e.get("chrf_e2x", "")]
                writer.writerow(row)


# --------------------------------------------------------------------------

def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="salt69", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp, languages=True):
        sp.add_argument("--revision", default=REVISION,
                        help="dataset revision (default: the pinned commit)")
        if languages:
            sp.add_argument("--languages", nargs="+", metavar="CODE",
                            help="subset of language codes (default: all 67)")
            sp.add_argument("--limit", type=int,
                            help="first N rows per language: pilots and smoke tests")

    g = sub.add_parser("generate", help="translate with an OpenAI-compatible API")
    common(g)
    g.add_argument("--config", type=Path, help="models YAML (see models.example.yaml)")
    g.add_argument("--name", action="append", help="run name; with --config, which entries")
    g.add_argument("--all", action="store_true", help="every model in --config")
    g.add_argument("--model", help="provider model id, e.g. openai/gpt-5.5")
    g.add_argument("--base-url")
    g.add_argument("--api-key-env")
    g.add_argument("--reasoning-effort",
                   help="e.g. high, xhigh, max; 'default' sends nothing (default: high)")
    g.add_argument("--max-tokens", type=int)
    g.add_argument("--temperature", type=float)
    g.add_argument("--concurrency", type=int)
    g.add_argument("--system-prompt")
    g.add_argument("--extra-body", help="JSON merged into every request body")
    g.add_argument("--runs", type=Path, default=Path("runs"))
    g.set_defaults(func=cmd_generate)

    pr = sub.add_parser("prompts", help="export all requests as JSONL (batch APIs)")
    common(pr)
    pr.add_argument("--out", type=Path, required=True)
    pr.set_defaults(func=cmd_prompts)

    s = sub.add_parser("score", help="score a predictions.jsonl")
    common(s, languages=False)
    s.add_argument("predictions", type=Path)
    s.add_argument("--name", help="result name (default: the predictions' folder)")
    s.add_argument("--results", type=Path, default=Path("results"))
    s.add_argument("--allow-partial", action="store_true")
    s.add_argument("--scored", action="store_true",
                   help="also write sentence-level scores (local only, has no refs)")
    s.set_defaults(func=cmd_score)

    lb = sub.add_parser("leaderboard", help="table of all complete results")
    lb.add_argument("--results", type=Path, default=Path("results"))
    lb.add_argument("--out", type=Path, help="also write the table as markdown")
    lb.add_argument("--per-language", type=Path, help="wide CSV: language × model")
    lb.set_defaults(func=cmd_leaderboard)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
