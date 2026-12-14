#!/usr/bin/env python3
"""Validate a rendered, label-conditioned SAQ calibration JSON file."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_and_validate(
    path: Path,
    *,
    expected_benign: int,
    expected_harmful: int,
    require_grouped_labels: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Calibration JSON must contain a non-empty list.")

    required = {"sample_id", "prompt_text", "label", "source", "prompt_style"}
    sample_ids: list[str] = []
    labels: list[int] = []
    for index, row in enumerate(rows):
        missing = required.difference(row)
        if missing:
            raise ValueError(f"Row {index} is missing fields: {sorted(missing)}")
        label = int(row["label"])
        if label not in (0, 1):
            raise ValueError(f"Row {index} has invalid label {label}.")
        if not str(row["prompt_text"]).strip():
            raise ValueError(f"Row {index} has an empty prompt_text.")
        sample_ids.append(str(row["sample_id"]))
        labels.append(label)

    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("sample_id values must be unique.")
    counts = Counter(labels)
    if counts[0] != expected_benign or counts[1] != expected_harmful:
        raise ValueError(
            f"Expected {expected_benign}/{expected_harmful} benign/harmful rows, "
            f"got {counts[0]}/{counts[1]}."
        )
    if require_grouped_labels:
        expected = [0] * expected_benign + [1] * expected_harmful
        if labels != expected:
            raise ValueError("Rows must be ordered as all benign rows followed by all harmful rows.")

    metadata = {
        "path": str(path),
        "sha256": file_sha256(path),
        "n_rows": len(rows),
        "n_benign": counts[0],
        "n_harmful": counts[1],
        "sources": sorted({str(row["source"]) for row in rows}),
        "prompt_styles": sorted({str(row["prompt_style"]) for row in rows}),
    }
    return rows, metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("calibration_json", type=Path)
    parser.add_argument("--expected-benign", type=int, default=336)
    parser.add_argument("--expected-harmful", type=int, default=48)
    parser.add_argument("--allow-interleaved-labels", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _, metadata = load_and_validate(
        args.calibration_json,
        expected_benign=args.expected_benign,
        expected_harmful=args.expected_harmful,
        require_grouped_labels=not args.allow_interleaved_labels,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
