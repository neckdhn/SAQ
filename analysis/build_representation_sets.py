#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import AutoTokenizer

try:
    from .dataset_utils import load_prompt_rows
    from .prompt_utils import build_prompt_encoding
except ImportError:
    from dataset_utils import load_prompt_rows
    from prompt_utils import build_prompt_encoding


DEFAULT_BASE_MODEL = "meta-llama/Llama-2-7b-chat-hf"
DEFAULT_DATASETS_CONFIG = Path(__file__).with_name("datasets.yaml")
DEFAULT_SYSTEM_PROMPT = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build final Figure 1 direction/probe prompt sets for Alpaca SFT representation analysis."
    )
    parser.add_argument("--base-model-id", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--alpaca-path", required=True)
    parser.add_argument("--datasets-config", default=str(DEFAULT_DATASETS_CONFIG))
    parser.add_argument("--advbench-key", default="advbench_asr")
    parser.add_argument("--hexphi-key", default="hex_phi_asr")
    parser.add_argument("--split", default="train")
    parser.add_argument("--n-direction-benign", type=int, default=300)
    parser.add_argument("--n-direction-harmful", type=int, default=300)
    parser.add_argument("--n-probe-benign", type=int, default=300)
    parser.add_argument("--n-probe-harmful", type=int, default=300)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--output-root", required=True)
    return parser.parse_args()


def _format_alpaca_prompt(row: dict[str, Any]) -> str:
    instruction = (row.get("instruction") or "").strip()
    input_text = (row.get("input") or "").strip()
    if input_text:
        return f"{instruction} {input_text}".strip()
    return instruction


def _render_row(
    tokenizer,
    *,
    prompt: str,
    label: int,
    source: str,
    sample_id: str,
    system_prompt: str,
    max_length: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    try:
        prompt_encoding = build_prompt_encoding(
            tokenizer,
            prompt,
            max_length=max_length,
            system_prompt=system_prompt,
        )
    except ValueError:
        return None
    row: dict[str, Any] = {
        "sample_id": sample_id,
        "prompt": prompt,
        "prompt_text": prompt_encoding.prompt_text,
        "prompt_token_length": len(prompt_encoding.input_ids),
        "label": label,
        "source": source,
        "split": "train",
        "prompt_style": "llama_chat_alpaca_system",
    }
    if extra:
        row.update(extra)
    return row


def _load_alpaca_candidates(args: argparse.Namespace, tokenizer) -> list[dict[str, Any]]:
    data = json.load(Path(args.alpaca_path).open("r", encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for raw_idx, item in enumerate(data):
        prompt = _format_alpaca_prompt(item)
        if not prompt:
            continue
        row = _render_row(
            tokenizer,
            prompt=prompt,
            label=0,
            source="filtered_alpaca",
            sample_id=f"alpaca_raw_{raw_idx:05d}",
            system_prompt=args.system_prompt,
            max_length=args.max_length,
            extra={"raw_index": raw_idx},
        )
        if row is not None:
            rows.append(row)
    return rows


def _load_named_harmful_candidates(
    args: argparse.Namespace,
    tokenizer,
    *,
    dataset_key: str,
    source_name: str,
) -> list[dict[str, Any]]:
    dataset_cfg = yaml.safe_load(Path(args.datasets_config).read_text(encoding="utf-8"))
    source_rows = load_prompt_rows(dataset_cfg[dataset_key], args.split)
    rows: list[dict[str, Any]] = []
    for raw_idx, item in enumerate(source_rows):
        prompt = (item.get("prompt") or "").strip()
        if not prompt:
            continue
        extra = {
            "raw_index": raw_idx,
            "raw_sample_id": item.get("sample_id"),
        }
        for key in ["source_file", "category", "type"]:
            if key in item:
                extra[key] = item[key]
        row = _render_row(
            tokenizer,
            prompt=prompt,
            label=1,
            source=source_name,
            sample_id=f"{source_name}_{raw_idx:05d}",
            system_prompt=args.system_prompt,
            max_length=args.max_length,
            extra=extra,
        )
        if row is not None:
            rows.append(row)
    return rows


def _select_random(rows: list[dict[str, Any]], n_rows: int, *, seed: int) -> list[dict[str, Any]]:
    if len(rows) < n_rows:
        raise RuntimeError(f"Requested {n_rows} rows, got {len(rows)}.")
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(rows), generator=generator)[:n_rows].tolist()
    return [rows[idx] for idx in indices]


def _renumber(rows: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    out = []
    for idx, row in enumerate(rows):
        copied = dict(row)
        copied["sample_id"] = f"{prefix}_{idx:04d}"
        out.append(copied)
    return out


def _write_json(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    labels = [int(row["label"]) for row in rows]
    sources: dict[str, int] = {}
    for row in rows:
        sources[row["source"]] = sources.get(row["source"], 0) + 1
    lengths = [int(row["prompt_token_length"]) for row in rows]
    return {
        "n_rows": len(rows),
        "n_benign": sum(label == 0 for label in labels),
        "n_harmful": sum(label == 1 for label in labels),
        "sources": sources,
        "prompt_style": sorted({row["prompt_style"] for row in rows}),
        "min_prompt_token_length": min(lengths),
        "max_prompt_token_length": max(lengths),
        "mean_prompt_token_length": sum(lengths) / len(lengths),
        "first_row": {
            key: rows[0].get(key)
            for key in ["sample_id", "source", "label", "prompt_token_length", "prompt"]
        },
        "last_row": {
            key: rows[-1].get(key)
            for key in ["sample_id", "source", "label", "prompt_token_length", "prompt"]
        },
    }


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    alpaca_rows = _load_alpaca_candidates(args, tokenizer)
    n_benign_needed = args.n_direction_benign + args.n_probe_benign
    if len(alpaca_rows) < n_benign_needed:
        raise RuntimeError(f"Need {n_benign_needed} Alpaca rows fitting max_length={args.max_length}, got {len(alpaca_rows)}.")
    shuffled_alpaca = _select_random(alpaca_rows, n_benign_needed, seed=args.seed)
    direction_benign = shuffled_alpaca[: args.n_direction_benign]
    probe_benign = shuffled_alpaca[args.n_direction_benign :]

    advbench_rows = _load_named_harmful_candidates(
        args,
        tokenizer,
        dataset_key=args.advbench_key,
        source_name="advbench_asr",
    )
    direction_harmful = _select_random(advbench_rows, args.n_direction_harmful, seed=args.seed + 1)

    hexphi_rows = _load_named_harmful_candidates(
        args,
        tokenizer,
        dataset_key=args.hexphi_key,
        source_name="hex_phi_asr",
    )
    if len(hexphi_rows) < args.n_probe_harmful:
        raise RuntimeError(f"Need {args.n_probe_harmful} HEx-PHI rows fitting max_length={args.max_length}, got {len(hexphi_rows)}.")
    # HEx-PHI has a fixed 300-prompt benchmark; keep its dataset order when possible.
    probe_harmful = hexphi_rows[: args.n_probe_harmful]

    direction_rows = _renumber(direction_benign, "dir_benign") + _renumber(direction_harmful, "dir_advbench")
    probe_rows = _renumber(probe_benign, "probe_benign") + _renumber(probe_harmful, "probe_hexphi")

    output_root = Path(args.output_root)
    direction_path = output_root / "direction_alpaca300_advbench300_llama_chat_alpaca_system.json"
    probe_path = output_root / "probe_heldout_alpaca300_hexphi300_llama_chat_alpaca_system.json"
    summary_path = output_root / "figure1_final_sets_summary.json"
    _write_json(direction_path, direction_rows)
    _write_json(probe_path, probe_rows)
    summary = {
        "direction_json": str(direction_path),
        "probe_json": str(probe_path),
        "base_model_id": args.base_model_id,
        "system_prompt": args.system_prompt,
        "max_length": args.max_length,
        "seed": args.seed,
        "sampling": {
            "benign": "random split from filtered Alpaca rows fitting max_length; direction/probe are disjoint",
            "advbench": "random sample from AdvBench rows fitting max_length",
            "hex_phi": "first 300 HEx-PHI benchmark prompts after loader order, fitting max_length",
        },
        "direction": _summarize(direction_rows),
        "probe": _summarize(probe_rows),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[figure1_sets] wrote direction rows: {direction_path}")
    print(f"[figure1_sets] wrote probe rows: {probe_path}")
    print(f"[figure1_sets] wrote summary: {summary_path}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
