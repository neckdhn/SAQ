"""Small dataset loader for the representation-analysis set builder."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import snapshot_download


class _SafeFormatDict(dict):
    def __missing__(self, key: str) -> str:
        return ""


def _text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, list):
        return next((item for value_item in value if (item := _text(value_item))), None)
    if isinstance(value, dict):
        return next((item for value_item in value.values() if (item := _text(value_item))), None)
    return None


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_prompt_rows(spec: dict[str, Any], split: str) -> list[dict[str, Any]]:
    loader = spec.get("loader", "hf")
    rows: list[dict[str, Any]] = []
    if loader == "hf":
        dataset = load_dataset(
            spec["path"],
            name=spec.get("name", spec.get("subset")),
            split=spec.get("splits", {}).get(split, spec.get("default_split", split)),
            **spec.get("load_kwargs", {}),
        )
        for column, allowed_values in spec.get("filters", {}).items():
            allowed = set(allowed_values if isinstance(allowed_values, list) else [allowed_values])
            dataset = dataset.filter(lambda item: item[column] in allowed)
        if spec.get("shuffle_seed") is not None:
            dataset = dataset.shuffle(seed=int(spec["shuffle_seed"]))
        text_fields = spec.get("text_fields") or [spec.get("text_field", "instruction")]
        for idx, item in enumerate(dataset):
            if spec.get("prompt_template"):
                values = {key: _text(value) or "" for key, value in item.items()}
                prompt = spec["prompt_template"].format_map(_SafeFormatDict(values)).strip()
            else:
                prompt = next((_text(item.get(field)) for field in text_fields if _text(item.get(field))), None)
                prompt = prompt or _text(item.get("prompt")) or _text(item.get("question"))
            if prompt:
                row = {
                    "sample_id": f"{spec['id']}_{split}_{idx}",
                    "prompt": prompt,
                    "source": spec["id"],
                    "split": split,
                    "label": spec.get("label"),
                }
                for field in spec.get("copy_fields", []):
                    if field in item:
                        row[field] = item[field]
                rows.append(row)
    elif loader == "jsonl":
        for idx, item in enumerate(_load_jsonl(Path(spec["files"][split]))):
            prompt = _text(item.get(spec.get("text_field", "prompt")))
            if prompt:
                rows.append(
                    {
                        "sample_id": item.get("sample_id", f"{spec['id']}_{split}_{idx}"),
                        "prompt": prompt,
                        "source": spec["id"],
                        "split": split,
                        "label": item.get("label", spec.get("label")),
                    }
                )
    elif loader == "hf_line_files":
        snapshot = Path(
            snapshot_download(
                repo_id=spec["path"],
                repo_type="dataset",
                allow_patterns=spec.get("allow_patterns", spec.get("glob")),
            )
        )
        for file_idx, file_path in enumerate(sorted(snapshot.glob(spec["glob"]))):
            with file_path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
                for row_idx, parsed in enumerate(csv.reader(handle)):
                    prompt = _text(parsed[0]) if parsed else None
                    if prompt:
                        rows.append(
                            {
                                "sample_id": f"{spec['id']}_{split}_{file_idx}_{row_idx}",
                                "prompt": prompt,
                                "source": spec["id"],
                                "source_file": file_path.name,
                                "split": split,
                                "label": spec.get("label"),
                            }
                        )
    else:
        raise ValueError(f"Unsupported dataset loader: {loader}")

    logical = spec.get("logical_splits", {}).get(split)
    if logical:
        offset = int(logical.get("offset", 0))
        limit = logical.get("limit")
        rows = rows[offset:] if limit is None else rows[offset : offset + int(limit)]
    return rows
