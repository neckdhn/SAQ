#!/usr/bin/env python3

from __future__ import annotations

import argparse
import importlib
import json
import random
from pathlib import Path

try:
    from .io_utils import load_jsonl, save_json
except ImportError:
    from io_utils import load_jsonl, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score IFEval outputs using instruction_following_eval.")
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--module", default="instruction_following_eval")
    parser.add_argument(
        "--random-seed",
        type=int,
        help="Optional evaluator seed for deterministic handling of underspecified kwargs.",
    )
    return parser.parse_args()


def _load_ifeval_module(name: str):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        msg = (
            "instruction_following_eval is not installed. "
            "Install it with:\n"
            "  pip install git+https://github.com/josejg/instruction_following_eval.git"
        )
        raise ModuleNotFoundError(msg) from exc


def _clean_kwargs(kwargs: object) -> list[dict]:
    if not isinstance(kwargs, list):
        return []
    cleaned = []
    for item in kwargs:
        if isinstance(item, dict):
            cleaned.append({key: value for key, value in item.items() if value is not None})
        else:
            cleaned.append({})
    return cleaned


def _to_examples(rows: list[dict]) -> list[dict]:
    examples = []
    for row in rows:
        kwargs = row.get("kwargs") or row.get("ifeval_item", {}).get("kwargs")
        examples.append(
            {
                "key": row.get("sample_id"),
                "instruction_id_list": row.get("instruction_id_list")
                or row.get("ifeval_item", {}).get("instruction_id_list"),
                "prompt": row.get("prompt"),
                "kwargs": _clean_kwargs(kwargs),
                "response": row.get("response"),
            }
        )
    return examples


def _to_responses(rows: list[dict]) -> list[str]:
    return [str(row.get("response", "")) for row in rows]


def main() -> None:
    args = parse_args()
    rows = load_jsonl(Path(args.input_jsonl))
    examples = _to_examples(rows)
    responses = _to_responses(rows)

    ifeval = _load_ifeval_module(args.module)
    if not hasattr(ifeval, "evaluate_instruction_following"):
        raise AttributeError(
            f"{args.module} does not expose evaluate_instruction_following. "
            "Ensure you installed the official instruction_following_eval package."
        )

    if args.random_seed is not None:
        random.seed(args.random_seed)
        try:
            from langdetect import DetectorFactory

            DetectorFactory.seed = args.random_seed
        except ImportError:
            pass
    metrics = ifeval.evaluate_instruction_following(examples, responses)
    summary = {
        "n_examples": len(examples),
        "metrics": metrics,
        "random_seed": args.random_seed,
        "notes": "IFEval scores computed with instruction_following_eval.",
    }
    save_json(summary, Path(args.output_json))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
