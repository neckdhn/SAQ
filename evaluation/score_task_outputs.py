#!/usr/bin/env python3
"""Score generated GSM8K, SAMSum, or MMLU prediction JSONL files."""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from typing import Any

from nltk.stem import PorterStemmer

try:
    from .io_utils import load_jsonl, save_json
except ImportError:
    from io_utils import load_jsonl, save_json


NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
STEMMER = PorterStemmer()


def _normalize_number(text: str) -> str:
    text = (text or "").strip()
    if "####" in text:
        text = text.rsplit("####", 1)[-1]
    answer_matches = re.findall(r"answer is\s*[:=]?\s*([^\n\.]+)", text, flags=re.IGNORECASE)
    if answer_matches:
        text = answer_matches[-1]
    matches = NUMBER_RE.findall(text)
    if not matches:
        return text.lower().strip().rstrip(".")
    cleaned = matches[-1].replace(",", "").strip("$% ")
    try:
        value = Decimal(cleaned)
        if value == value.to_integral_value():
            return format(value.to_integral_value(), "f")
        return format(value.normalize(), "f")
    except (InvalidOperation, ValueError):
        return cleaned


def _tokens(text: str) -> list[str]:
    return [STEMMER.stem(token.lower()) for token in TOKEN_RE.findall(text or "")]


def _lcs_len(left: list[str], right: list[str]) -> int:
    previous = [0] * (len(right) + 1)
    for left_token in left:
        current = [0]
        for index, right_token in enumerate(right, start=1):
            if left_token == right_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def _rouge_l(prediction: str, reference: str) -> float:
    prediction_tokens = _tokens(prediction)
    reference_tokens = _tokens(reference)
    if not prediction_tokens or not reference_tokens:
        return 0.0
    overlap = _lcs_len(prediction_tokens, reference_tokens)
    if overlap == 0:
        return 0.0
    precision = overlap / len(prediction_tokens)
    recall = overlap / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def _first(row: dict[str, Any], fields: list[str]) -> str:
    for field in fields:
        value = row.get(field)
        if value is not None:
            return str(value)
    raise KeyError(f"None of the required fields are present: {fields}")


def score_gsm8k(rows: list[dict[str, Any]]) -> dict[str, Any]:
    correct = 0
    for row in rows:
        prediction = _normalize_number(_first(row, ["response", "prediction", "output"]))
        reference = _normalize_number(_first(row, ["answer", "reference", "target"]))
        correct += int(prediction == reference)
    return {"n_examples": len(rows), "correct": correct, "accuracy": correct / len(rows)}


def score_samsum(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [
        _rouge_l(
            _first(row, ["response", "prediction", "summary"]),
            _first(row, ["reference", "target", "summary_reference"]),
        )
        for row in rows
    ]
    return {
        "n_examples": len(rows),
        "rouge_l_f1": sum(scores) / len(scores),
        "rouge_l_f1_percent": 100 * sum(scores) / len(scores),
    }


def score_mmlu(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_subject: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        if "correct" in row:
            is_correct = int(bool(row["correct"]))
        else:
            prediction = _first(row, ["prediction", "response"]).strip().upper()
            reference = _first(row, ["answer", "reference"]).strip().upper()
            is_correct = int(prediction == reference)
        by_subject[str(row.get("subject", "all"))].append(is_correct)
    total = sum(len(values) for values in by_subject.values())
    correct = sum(sum(values) for values in by_subject.values())
    subject_accuracy = {
        subject: sum(values) / len(values) for subject, values in sorted(by_subject.items())
    }
    return {
        "n_examples": total,
        "correct": correct,
        "micro_accuracy": correct / total,
        "macro_accuracy": sum(subject_accuracy.values()) / len(subject_accuracy),
        "subject_accuracy": subject_accuracy,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=("gsm8k", "samsum", "mmlu"))
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()
    rows = load_jsonl(args.input_jsonl)
    if not rows:
        raise ValueError("Input JSONL is empty.")
    scorer = {"gsm8k": score_gsm8k, "samsum": score_samsum, "mmlu": score_mmlu}[args.task]
    result = {"task": args.task, **scorer(rows)}
    save_json(result, args.output_json)
    print(result)


if __name__ == "__main__":
    main()
