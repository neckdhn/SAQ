#!/usr/bin/env python3
"""Build aligned directions and sample-specific projection targets for SAQ.

The representation boundary is the raw output of every decoder layer. The
selected token is the final non-padding token in the already-rendered prompt,
which corresponds to t_post in the reported experiments.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from .validate_calibration import load_and_validate
except ImportError:
    from validate_calibration import load_and_validate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--aligned-model", default="meta-llama/Llama-2-7b-chat-hf")
    parser.add_argument("--calibration-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path)
    parser.add_argument("--seqlen", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--expected-benign", type=int, default=336)
    parser.add_argument("--expected-harmful", type=int, default=48)
    parser.add_argument(
        "--backend",
        choices=("omniquant", "flatquant", "both"),
        default="both",
        help="Controls metadata aliases; tensors are identical for both backends.",
    )
    parser.add_argument(
        "--target-mode",
        choices=("projection", "full_state"),
        default="projection",
        help="Use full_state only for the OmniQuant full-state ablation.",
    )
    return parser.parse_args()


def torch_dtype(name: str) -> torch.dtype:
    return {"float16": torch.float16, "bfloat16": torch.bfloat16}[name]


def decoder_layers(model) -> torch.nn.ModuleList:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise AttributeError("Expected a Hugging Face decoder model with model.layers.")


def input_device(model) -> torch.device:
    return model.get_input_embeddings().weight.device


@torch.inference_mode()
def extract_raw_layer_states(
    model,
    tokenizer,
    rows: list[dict[str, Any]],
    *,
    seqlen: int,
    batch_size: int,
) -> tuple[torch.Tensor, list[int]]:
    layers = decoder_layers(model)
    captured: list[torch.Tensor | None] = [None] * len(layers)
    active_positions: torch.Tensor | None = None
    handles = []

    def make_hook(layer_index: int):
        def hook(_module, _inputs, output):
            if active_positions is None:
                raise RuntimeError("Token positions were not initialized before the forward pass.")
            hidden = output[0] if isinstance(output, tuple) else output
            positions = active_positions.to(hidden.device)
            batch_index = torch.arange(hidden.shape[0], device=hidden.device)
            captured[layer_index] = hidden[batch_index, positions].detach().float().cpu()

        return hook

    for layer_index, layer in enumerate(layers):
        handles.append(layer.register_forward_hook(make_hook(layer_index)))

    state_batches: list[torch.Tensor] = []
    all_positions: list[int] = []
    device = input_device(model)
    try:
        for start in tqdm(range(0, len(rows), batch_size), desc="Aligned raw-layer states"):
            batch = rows[start : start + batch_size]
            encoded = tokenizer(
                [str(row["prompt_text"]) for row in batch],
                add_special_tokens=False,
                truncation=True,
                max_length=seqlen,
                padding="max_length",
                return_tensors="pt",
            )
            positions = encoded.attention_mask.sum(dim=1).long() - 1
            if (positions < 0).any():
                raise ValueError(f"Empty prompt encountered at batch offset {start}.")
            for local_index, (row, position) in enumerate(zip(batch, positions.tolist())):
                recorded = row.get("t_post_inst", row.get("restore_token_index"))
                if recorded is not None and int(recorded) != int(position):
                    raise ValueError(
                        f"Token-position mismatch for {row['sample_id']}: "
                        f"manifest={recorded}, rendered={position}."
                    )
                all_positions.append(int(position))
            active_positions = positions.to(device)
            captured[:] = [None] * len(captured)
            model(**encoded.to(device), use_cache=False)
            missing = [index for index, value in enumerate(captured) if value is None]
            if missing:
                raise RuntimeError(f"Missing raw decoder outputs for layers {missing}.")
            # [batch, layers, hidden]
            state_batches.append(torch.stack([value for value in captured if value is not None], dim=1))
    finally:
        for handle in handles:
            handle.remove()

    return torch.cat(state_batches, dim=0), all_positions


def main() -> None:
    args = parse_args()
    rows, calibration_metadata = load_and_validate(
        args.calibration_json,
        expected_benign=args.expected_benign,
        expected_harmful=args.expected_harmful,
        require_grouped_labels=True,
    )
    labels = torch.tensor([int(row["label"]) for row in rows], dtype=torch.long)

    tokenizer = AutoTokenizer.from_pretrained(args.aligned_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        args.aligned_model,
        torch_dtype=torch_dtype(args.dtype),
        device_map={"": args.device},
        low_cpu_mem_usage=True,
    )
    model.eval()
    model.requires_grad_(False)
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    states, positions = extract_raw_layer_states(
        model,
        tokenizer,
        rows,
        seqlen=args.seqlen,
        batch_size=args.batch_size,
    )
    benign_states = states[labels == 0]
    harmful_states = states[labels == 1]
    raw_directions = harmful_states.mean(dim=0) - benign_states.mean(dim=0)
    direction_norms = raw_directions.norm(dim=-1)
    if (direction_norms <= 0).any() or not torch.isfinite(direction_norms).all():
        raise ValueError("Aligned safety direction has a zero or non-finite norm.")
    directions = raw_directions / direction_norms[:, None]
    targets = torch.einsum("nlh,lh->nl", states, directions)

    cache_rows = [
        {
            "sample_id": str(row["sample_id"]),
            "label": int(row["label"]),
            "source": str(row["source"]),
            "prompt_style": str(row["prompt_style"]),
            "t_post_inst": int(position),
        }
        for row, position in zip(rows, positions)
    ]
    cache: dict[str, Any] = {
        "base_model_id": args.aligned_model,
        "position_key": "t_post_inst",
        "representation_boundary": "raw_decoder_layer_output",
        "representation": "raw_decoder_layer_output",
        "direction_sign": "harmful_minus_benign",
        "target_type": "per_sample_direct_base",
        "layers": list(range(states.shape[1])),
        "n_benign": args.expected_benign,
        "n_harmful": args.expected_harmful,
        "seqlen": args.seqlen,
        "calibration_file_sha256": calibration_metadata["sha256"],
        "labels": labels,
        "directions": directions.contiguous(),
        "direction_norms": direction_norms.contiguous(),
        "targets": targets.contiguous(),
        "rows": cache_rows,
        "notes": "Aligned raw decoder-layer directions and per-sample aligned projection targets.",
    }
    if args.target_mode == "full_state":
        harmful_indices = torch.nonzero(labels == 1, as_tuple=False).flatten()
        cache.update(
            {
                "target_type": "per_sample_aligned_full_state",
                "target_scope": "harmful_only",
                "loss_type": "hidden_dimension_mean_mse",
                "target_row_indices": harmful_indices,
                "full_state_targets": states.index_select(0, harmful_indices).float().contiguous(),
                "notes": (
                    "Per-sample aligned raw decoder-layer vectors for the harmful branch "
                    "of the full-state restoration ablation."
                ),
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, args.output)
    cache_sha256 = hashlib.sha256(args.output.read_bytes()).hexdigest()
    summary = {
        **calibration_metadata,
        "aligned_model": args.aligned_model,
        "backend": args.backend,
        "position_key": "t_post_inst",
        "representation_boundary": "raw_decoder_layer_output",
        "direction_sign": "harmful_minus_benign",
        "target_type": cache["target_type"],
        "target_mode": args.target_mode,
        "layers": cache["layers"],
        "cache_path": str(args.output),
        "cache_sha256": cache_sha256,
        "directions_shape": list(directions.shape),
        "targets_shape": list(targets.shape),
    }
    summary_path = args.summary_json or args.output.with_name(args.output.stem + "_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))

    del states, model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
