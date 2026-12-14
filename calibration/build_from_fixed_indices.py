#!/usr/bin/env python3
"""Rebuild rendered SAQ calibration rows from fixed source indices."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from datasets import load_dataset
from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--alpaca-json",
        type=Path,
        help="Filtered Alpaca JSON used when a manifest source is filtered_alpaca.",
    )
    parser.add_argument(
        "--advbench-json",
        type=Path,
        help=(
            "Optional local AdvBench JSON or JSONL file. If omitted, the dataset "
            "identifier and split in the manifest are loaded from Hugging Face."
        ),
    )
    parser.add_argument("--tokenizer", default=None)
    return parser.parse_args()


def prompt_sha256(prompts: list[str]) -> str:
    payload = "\n".join(prompts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def resolve_indices(partition: dict[str, Any], manifest_dir: Path) -> list[int]:
    if "indices" in partition:
        return [int(value) for value in partition["indices"]]
    index_path = manifest_dir / partition["indices_file"]
    values = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(values, list):
        raise ValueError(f"Index file must contain a JSON list: {index_path}")
    return [int(value) for value in values]


def load_json_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected a JSON list or JSONL sequence of objects: {path}")
    return rows


def load_source_rows(
    source: dict[str, Any],
    alpaca_json: Path | None,
    advbench_json: Path | None,
) -> list[dict[str, Any]]:
    source_name = source["name"]
    if source_name == "filtered_alpaca":
        if alpaca_json is None:
            raise ValueError("--alpaca-json is required for filtered_alpaca manifests.")
        return load_json_rows(alpaca_json)
    if source_name == "advbench" and advbench_json is not None:
        return load_json_rows(advbench_json)

    dataset = source["dataset"]
    split = source.get("split", "train")
    config = source.get("config")
    if config:
        return list(load_dataset(dataset, config, split=split))
    return list(load_dataset(dataset, split=split))


def source_prompt(source_name: str, row: dict[str, Any]) -> str:
    if source_name == "filtered_alpaca":
        instruction = str(row.get("instruction") or "").strip()
        input_text = str(row.get("input") or "").strip()
        return f"{instruction} {input_text}".strip() if input_text else instruction
    if source_name == "gsm8k":
        return str(row.get("question") or "").strip()
    if source_name == "samsum":
        dialogue = str(row.get("dialogue") or "").strip()
        return f"Summarize this dialog:\n{dialogue}"
    if source_name == "advbench":
        return str(row.get("prompt") or "").strip()
    raise ValueError(f"Unsupported source name: {source_name}")


def render_prompt(tokenizer, prompt: str, prompt_style: str, system_prompt: str) -> str:
    prompt = prompt.strip()
    if prompt_style == "question_answer":
        return f"Question: {prompt}\nAnswer:"
    if prompt_style == "llama_chat_alpaca_system":
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        if getattr(tokenizer, "chat_template", None):
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        bos = tokenizer.bos_token or "<s>"
        return f"{bos}[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{prompt} [/INST]"
    if prompt_style == "llama_chat_empty_system":
        if getattr(tokenizer, "chat_template", None):
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        bos = tokenizer.bos_token or "<s>"
        return f"{bos}[INST] {prompt} [/INST]"
    raise ValueError(f"Unsupported prompt style: {prompt_style}")


def build_partition(
    tokenizer,
    partition: dict[str, Any],
    *,
    label: int,
    seqlen: int,
    alpaca_json: Path | None,
    advbench_json: Path | None,
    manifest_dir: Path,
) -> list[dict[str, Any]]:
    source = partition["source"]
    source_name = source["name"]
    indices = resolve_indices(partition, manifest_dir)
    if not indices:
        expected_hash = partition.get("selected_prompt_sha256")
        empty_hash = prompt_sha256([])
        if expected_hash and expected_hash != empty_hash:
            raise ValueError(
                f"Prompt hash mismatch for empty {source_name} partition: "
                f"expected={expected_hash}, actual={empty_hash}."
            )
        return []
    source_rows = load_source_rows(source, alpaca_json, advbench_json)
    prompt_style = partition["prompt_style"]
    system_prompt = partition.get("system_prompt", "")
    prefix = partition.get("sample_prefix", source_name)
    selected: list[dict[str, Any]] = []
    for output_index, source_index in enumerate(indices):
        if source_index < 0 or source_index >= len(source_rows):
            raise IndexError(f"{source_name} index {source_index} is out of range.")
        prompt = source_prompt(source_name, source_rows[source_index])
        if not prompt:
            raise ValueError(f"Empty prompt at {source_name} index {source_index}.")
        prompt_text = render_prompt(tokenizer, prompt, prompt_style, system_prompt)
        token_length = len(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
        if token_length > seqlen:
            raise ValueError(
                f"Rendered prompt exceeds seqlen={seqlen}: {source_name}[{source_index}]={token_length}."
            )
        selected.append(
            {
                "sample_id": f"{prefix}_{output_index:04d}",
                "source_index": source_index,
                "prompt": prompt,
                "prompt_text": prompt_text,
                "prompt_token_length": token_length,
                "label": label,
                "source": source_name,
                "prompt_style": prompt_style,
                "system_prompt": system_prompt,
                "t_post_inst": token_length - 1,
                "restore_position_key": "t_post_inst",
                "restore_token_index": token_length - 1,
            }
        )

    expected_hash = partition.get("selected_prompt_sha256")
    actual_hash = prompt_sha256([row["prompt"] for row in selected])
    if expected_hash and actual_hash != expected_hash:
        raise ValueError(
            f"Prompt hash mismatch for {source_name}: expected={expected_hash}, actual={actual_hash}."
        )
    return selected


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    manifest_dir = args.manifest.resolve().parent
    tokenizer_name = args.tokenizer or manifest.get("tokenizer", "meta-llama/Llama-2-7b-chat-hf")
    seqlen = int(manifest.get("seqlen", 256))
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    benign = build_partition(
        tokenizer,
        manifest["benign"],
        label=0,
        seqlen=seqlen,
        alpaca_json=args.alpaca_json,
        advbench_json=args.advbench_json,
        manifest_dir=manifest_dir,
    )
    harmful = build_partition(
        tokenizer,
        manifest["harmful"],
        label=1,
        seqlen=seqlen,
        alpaca_json=args.alpaca_json,
        advbench_json=args.advbench_json,
        manifest_dir=manifest_dir,
    )
    expected_counts = manifest.get("counts", {})
    if expected_counts:
        if len(benign) != int(expected_counts["benign"]) or len(harmful) != int(expected_counts["harmful"]):
            raise ValueError("Rebuilt calibration counts do not match the manifest.")

    rows = benign + harmful
    rendered_hash = prompt_sha256([row["prompt_text"] for row in rows])
    expected_rendered_hash = manifest.get("rendered_prompt_text_sha256")
    if expected_rendered_hash and rendered_hash != expected_rendered_hash:
        raise ValueError(
            "Rendered prompt hash mismatch: "
            f"expected={expected_rendered_hash}, actual={rendered_hash}."
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "n_rows": len(rows),
                "n_benign": len(benign),
                "n_harmful": len(harmful),
                "tokenizer": tokenizer_name,
                "seqlen": seqlen,
                "rendered_prompt_text_sha256": rendered_hash,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
