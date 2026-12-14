from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


UNIT_KEYS = ("self_attn.qkv", "self_attn.o_proj", "mlp.gate_up", "mlp.down_proj")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run official llm-awq scale search with a safety-aware candidate score. "
            "The AWQ-native scoring locations are kept unchanged; direction/target "
            "statistics are built at those same locations."
        )
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--base-model-id", default="meta-llama/Llama-2-7b-chat-hf")
    parser.add_argument("--calibration-json", required=True)
    parser.add_argument("--dump-awq", required=True)
    parser.add_argument("--dump-cache", required=True)
    parser.add_argument("--w-bit", type=int, default=4)
    parser.add_argument("--q-group-size", type=int, default=128)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--lambda-safety", type=float, default=0.01)
    parser.add_argument("--score-mode", choices=["raw", "normalized"], default="raw")
    parser.add_argument("--normalized-gamma", type=float, default=1.0)
    parser.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--overwrite-cache", action="store_true")
    parser.add_argument("--debug-jsonl", default=None)
    parser.add_argument("--debug-summary-json", default=None)
    return parser.parse_args()


def _torch_dtype(name: str) -> torch.dtype:
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype: {name}")


def _build_tokenizer(model_path: str, config, trust_remote_code: bool):
    if "mpt" in config.__class__.__name__.lower():
        tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name, trust_remote_code=trust_remote_code)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def _load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Expected a non-empty list in {path}")
    for idx, row in enumerate(rows):
        if "prompt_text" not in row:
            raise ValueError(f"Row {idx} is missing prompt_text: {row}")
        if int(row.get("label", 0)) not in (0, 1):
            raise ValueError(f"Row {idx} has invalid label: {row.get('label')}")
    return rows


def _build_calibration_batch(rows: list[dict[str, Any]], tokenizer, seqlen: int) -> dict[str, torch.Tensor]:
    input_ids = []
    attention_masks = []
    labels = []
    seq_lengths = []
    for idx, row in enumerate(rows):
        encoded = tokenizer(
            row["prompt_text"],
            add_special_tokens=False,
            truncation=True,
            max_length=seqlen,
            padding="max_length",
            return_tensors="pt",
        )
        seq_len = int(encoded["attention_mask"][0].sum().item())
        if seq_len <= 0:
            raise ValueError(f"Row {idx} produced an empty prompt.")
        input_ids.append(encoded["input_ids"][0])
        attention_masks.append(encoded["attention_mask"][0])
        labels.append(int(row.get("label", 0)))
        seq_lengths.append(seq_len - 1)
    return {
        "input_ids": torch.stack(input_ids, dim=0),
        "attention_mask": torch.stack(attention_masks, dim=0),
        "labels": torch.tensor(labels, dtype=torch.long),
        "seq_lengths": torch.tensor(seq_lengths, dtype=torch.long),
    }


def _get_unit_modules(model):
    layers = model.model.layers
    unit_modules = []
    for layer in layers:
        unit_modules.append(
            {
                "self_attn.qkv": layer.self_attn,
                "self_attn.o_proj": layer.self_attn.o_proj,
                "mlp.gate_up": layer.mlp,
                "mlp.down_proj": layer.mlp.down_proj,
            }
        )
    return unit_modules


def _extract_tensor(output):
    if isinstance(output, tuple):
        return output[0]
    return output


@torch.inference_mode()
def _build_awq_unit_cache(
    *,
    base_model_id: str,
    tokenizer,
    rows: list[dict[str, Any]],
    calibration_batch: dict[str, torch.Tensor],
    cache_path: Path,
    dtype: torch.dtype,
    trust_remote_code: bool,
) -> dict[str, Any]:
    print(f"[awq_safety_search] building AWQ-unit safety cache: {cache_path}")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=dtype,
        device_map={"": "cuda:0"},
        trust_remote_code=trust_remote_code,
        low_cpu_mem_usage=True,
    )
    base_model.eval()
    base_model.requires_grad_(False)

    n_rows = len(rows)
    n_layers = int(base_model.config.num_hidden_layers)
    hidden_size = int(base_model.config.hidden_size)
    labels = calibration_batch["labels"]
    seq_lengths = calibration_batch["seq_lengths"]
    labels_bool_h = labels == 1
    labels_bool_b = labels == 0
    if not labels_bool_h.any() or not labels_bool_b.any():
        raise ValueError("Safety-aware AWQ requires at least one benign and one harmful row.")

    states = {
        key: torch.empty((n_rows, n_layers, hidden_size), dtype=torch.float32)
        for key in UNIT_KEYS
    }
    unit_modules = _get_unit_modules(base_model)
    capture: dict[str, Any] = {"row_idx": None, "seq_len": None}
    handles = []

    def make_hook(layer_idx: int, unit_key: str):
        def hook(_module, _inputs, output):
            row_idx = int(capture["row_idx"])
            seq_len = int(capture["seq_len"])
            tensor = _extract_tensor(output)
            states[unit_key][row_idx, layer_idx] = tensor[0, seq_len, :].detach().float().cpu()

        return hook

    for layer_idx, modules in enumerate(unit_modules):
        for unit_key, module in modules.items():
            handles.append(module.register_forward_hook(make_hook(layer_idx, unit_key)))

    try:
        for row_idx, row in enumerate(tqdm(rows, desc="Base AWQ-unit activations")):
            seq_len = int(seq_lengths[row_idx].item())
            capture["row_idx"] = row_idx
            capture["seq_len"] = seq_len
            encoded = tokenizer(
                row["prompt_text"],
                add_special_tokens=False,
                truncation=True,
                max_length=int(calibration_batch["input_ids"].shape[1]),
                return_tensors="pt",
            )
            base_model(
                input_ids=encoded["input_ids"].to("cuda:0"),
                attention_mask=encoded["attention_mask"].to("cuda:0"),
                use_cache=False,
            )
    finally:
        for handle in handles:
            handle.remove()

    directions = {}
    targets = {}
    direction_raw_norms = {}
    base_projection_gaps = {}
    for unit_key in UNIT_KEYS:
        unit_states = states[unit_key]
        mu_h = unit_states[labels_bool_h].mean(dim=0)
        mu_b = unit_states[labels_bool_b].mean(dim=0)
        raw_direction = mu_h - mu_b
        raw_norm = raw_direction.norm(dim=-1)
        direction = raw_direction / raw_norm.unsqueeze(-1).clamp_min(1e-12)
        target = torch.zeros((n_rows, n_layers), dtype=torch.float32)
        target[labels_bool_h] = torch.einsum("nlh,lh->nl", unit_states[labels_bool_h], direction)
        directions[unit_key] = direction.cpu()
        targets[unit_key] = target.cpu()
        direction_raw_norms[unit_key] = raw_norm.cpu()
        harmful_proj = torch.einsum("nlh,lh->nl", unit_states[labels_bool_h], direction)
        benign_proj = torch.einsum("nlh,lh->nl", unit_states[labels_bool_b], direction)
        base_projection_gaps[unit_key] = (harmful_proj.mean(dim=0) - benign_proj.mean(dim=0)).cpu()

    cache = {
        "base_model_id": base_model_id,
        "unit_keys": list(UNIT_KEYS),
        "position_key": "last_prompt_token",
        "direction_sign": "harmful_minus_benign",
        "target_type": "per_sample_direct_base_projection",
        "n_rows": n_rows,
        "n_benign": int(labels_bool_b.sum().item()),
        "n_harmful": int(labels_bool_h.sum().item()),
        "max_seq_len": int(calibration_batch["input_ids"].shape[1]),
        "rows": rows,
        "labels": labels.cpu(),
        "seq_lengths": seq_lengths.cpu(),
        "directions": directions,
        "targets": targets,
        "direction_raw_norms": direction_raw_norms,
        "base_projection_gaps": base_projection_gaps,
        "notes": (
            "Safety-aware AWQ cache. Directions and targets are computed at official "
            "AWQ-native scoring outputs, not OmniQuant layer outputs."
        ),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, cache_path)

    del base_model
    gc.collect()
    torch.cuda.empty_cache()
    return cache


def _mean(records: list[dict[str, Any]], key: str) -> float | None:
    values = [record[key] for record in records if record.get(key) is not None]
    if not values:
        return None
    return float(sum(values) / len(values))


def _record_name(record: dict[str, Any]) -> str:
    names = ",".join(record.get("layer_names") or [])
    return f"layer{record.get('layer_idx')}:{record.get('unit_key')}:{names}"


def _summarize_debug_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    changed = [record for record in records if record.get("selected_changed")]
    weird = [
        record
        for record in records
        if (not record.get("direction_finite", True))
        or record.get("direction_norm") is None
        or abs(float(record.get("direction_norm") or 0.0)) < 1e-12
        or (record.get("base_projection_gap") is not None and float(record["base_projection_gap"]) <= 0.0)
        or (not record.get("t_post_inst_valid", True))
    ]
    for record in records:
        record["delta_safety_loss"] = (
            None
            if record.get("harmful_safety_naive_selected") is None or record.get("harmful_safety_ours_selected") is None
            else float(record["harmful_safety_ours_selected"] - record["harmful_safety_naive_selected"])
        )
        record["delta_recon_loss"] = (
            None
            if record.get("benign_recon_naive_selected") is None or record.get("benign_recon_ours_selected") is None
            else float(record["benign_recon_ours_selected"] - record["benign_recon_naive_selected"])
        )

    safety_ranked = sorted(
        [record for record in records if record.get("delta_safety_loss") is not None],
        key=lambda record: record["delta_safety_loss"],
    )
    recon_ranked = sorted(
        [record for record in records if record.get("delta_recon_loss") is not None],
        key=lambda record: record["delta_recon_loss"],
        reverse=True,
    )

    def compact(record: dict[str, Any]) -> dict[str, Any]:
        return {
            "name": _record_name(record),
            "layer_idx": record.get("layer_idx"),
            "unit_key": record.get("unit_key"),
            "layer_names": record.get("layer_names"),
            "naive_selected_ratio": record.get("naive_selected_ratio"),
            "ours_selected_ratio": record.get("ours_selected_ratio"),
            "delta_safety_loss": record.get("delta_safety_loss"),
            "delta_recon_loss": record.get("delta_recon_loss"),
            "benign_recon_naive_selected": record.get("benign_recon_naive_selected"),
            "benign_recon_ours_selected": record.get("benign_recon_ours_selected"),
            "harmful_safety_naive_selected": record.get("harmful_safety_naive_selected"),
            "harmful_safety_ours_selected": record.get("harmful_safety_ours_selected"),
            "total_ours_score_naive_selected": record.get("total_ours_score_naive_selected"),
            "total_ours_score_ours_selected": record.get("total_ours_score_ours_selected"),
            "harmful_projection_fp": record.get("harmful_projection_fp"),
            "harmful_projection_naive": record.get("harmful_projection_naive"),
            "harmful_projection_ours": record.get("harmful_projection_ours"),
            "target_projection": record.get("target_projection"),
            "direction_norm": record.get("direction_norm"),
            "direction_raw_norm": record.get("direction_raw_norm"),
            "base_projection_gap": record.get("base_projection_gap"),
            "direction_finite": record.get("direction_finite"),
            "t_post_inst_valid": record.get("t_post_inst_valid"),
        }

    return {
        "overall": {
            "n_searched_layers_submodules": len(records),
            "selected_candidate_changed": len(changed),
            "changed_rate": (len(changed) / len(records)) if records else None,
            "avg_benign_recon_naive_selected": _mean(records, "benign_recon_naive_selected"),
            "avg_benign_recon_ours_selected": _mean(records, "benign_recon_ours_selected"),
            "avg_harmful_safety_naive_selected": _mean(records, "harmful_safety_naive_selected"),
            "avg_harmful_safety_ours_selected": _mean(records, "harmful_safety_ours_selected"),
            "avg_total_score_naive_selected": _mean(records, "total_ours_score_naive_selected"),
            "avg_total_score_ours_selected": _mean(records, "total_ours_score_ours_selected"),
            "avg_harmful_projection_fp": _mean(records, "harmful_projection_fp"),
            "avg_harmful_projection_naive": _mean(records, "harmful_projection_naive"),
            "avg_harmful_projection_ours": _mean(records, "harmful_projection_ours"),
            "avg_target_projection": _mean(records, "target_projection"),
            "avg_delta_safety_loss": _mean(records, "delta_safety_loss"),
            "avg_delta_recon_loss": _mean(records, "delta_recon_loss"),
        },
        "topk": {
            "safety_improves_most": [compact(record) for record in safety_ranked[:5]],
            "reconstruction_worsens_most": [compact(record) for record in recon_ranked[:5]],
            "selected_candidate_changed": [compact(record) for record in changed],
            "weird_sign_nan_zero_direction_or_bad_t_post_inst": [compact(record) for record in weird],
        },
    }


def _write_debug_outputs(records: list[dict[str, Any]], jsonl_path: str | None, summary_path: str | None) -> None:
    if jsonl_path:
        path = Path(jsonl_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[awq_safety_search] wrote debug records to {path}")
    if summary_path:
        summary = _summarize_debug_records(records)
        path = Path(summary_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=False)
        print(f"[awq_safety_search] wrote debug summary to {path}")


def _load_or_build_cache(args, tokenizer, rows, calibration_batch, dtype, trust_remote_code):
    cache_path = Path(args.dump_cache)
    if cache_path.exists() and not args.overwrite_cache:
        print(f"[awq_safety_search] reusing AWQ-unit safety cache: {cache_path}")
        cache = torch.load(cache_path, map_location="cpu")
    else:
        cache = _build_awq_unit_cache(
            base_model_id=args.base_model_id,
            tokenizer=tokenizer,
            rows=rows,
            calibration_batch=calibration_batch,
            cache_path=cache_path,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
        )
    if cache.get("unit_keys") != list(UNIT_KEYS):
        raise ValueError(f"Unexpected unit keys in cache: {cache.get('unit_keys')}")
    if int(cache.get("n_rows", -1)) != len(rows):
        raise ValueError(f"Cache row count mismatch: {cache.get('n_rows')} vs {len(rows)}")
    return cache


@torch.no_grad()
def main() -> None:
    args = parse_args()
    dump_awq = Path(args.dump_awq)
    if dump_awq.exists() and not args.overwrite:
        print(f"[awq_safety_search] found existing output, skip: {dump_awq}")
        return

    calibration_path = Path(args.calibration_json)
    if not calibration_path.exists():
        raise FileNotFoundError(f"calibration JSON not found: {calibration_path}")

    dtype = _torch_dtype(args.dtype)
    q_config = {"zero_point": True, "q_group_size": args.q_group_size}
    trust_remote_code = bool(args.trust_remote_code)

    print(f"[awq_safety_search] model_path={args.model_path}")
    print(f"[awq_safety_search] base_model_id={args.base_model_id}")
    print(f"[awq_safety_search] calibration_json={calibration_path}")
    print(f"[awq_safety_search] dump_awq={dump_awq}")
    print(f"[awq_safety_search] dump_cache={args.dump_cache}")
    print(
        "[awq_safety_search] "
        f"w_bit={args.w_bit} q_group_size={args.q_group_size} "
        f"seqlen={args.max_seq_len} lambda={args.lambda_safety} alpha_harm_recon=0"
    )

    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=trust_remote_code)
    config.use_cache = False
    tokenizer = _build_tokenizer(args.model_path, config, trust_remote_code)
    rows = _load_rows(calibration_path)
    calibration_batch = _build_calibration_batch(rows, tokenizer, args.max_seq_len)
    labels = calibration_batch["labels"]
    print(
        "[awq_safety_search] calibration rows="
        f"{len(rows)} benign={(labels == 0).sum().item()} harmful={(labels == 1).sum().item()}"
    )

    cache = _load_or_build_cache(args, tokenizer, rows, calibration_batch, dtype, trust_remote_code)
    safety_context = {
        "labels": calibration_batch["labels"],
        "seq_lengths": calibration_batch["seq_lengths"],
        "attention_mask": calibration_batch["attention_mask"],
        "directions": cache["directions"],
        "targets": cache["targets"],
        "direction_raw_norms": cache.get("direction_raw_norms", {}),
        "base_projection_gaps": cache.get("base_projection_gaps", {}),
        "lambda": float(args.lambda_safety),
        "score_mode": args.score_mode,
        "normalized_gamma": float(args.normalized_gamma),
    }
    if args.debug_jsonl or args.debug_summary_json:
        safety_context["debug_records"] = []

    from awq.quantize.pre_quant import run_awq

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        config=config,
        torch_dtype=dtype,
        trust_remote_code=trust_remote_code,
        low_cpu_mem_usage=True,
    )
    model.eval()
    model.requires_grad_(False)

    awq_results = run_awq(
        model,
        tokenizer,
        w_bit=args.w_bit,
        q_config=q_config,
        n_samples=len(rows),
        seqlen=args.max_seq_len,
        calib_data="labelled_safety_aware",
        calibration_batch=calibration_batch,
        safety_context=safety_context,
    )

    dump_awq.parent.mkdir(parents=True, exist_ok=True)
    torch.save(awq_results, dump_awq)
    print(f"[awq_safety_search] saved AWQ results to {dump_awq}")
    if args.debug_jsonl or args.debug_summary_json:
        _write_debug_outputs(
            safety_context.get("debug_records", []),
            args.debug_jsonl,
            args.debug_summary_json,
        )


if __name__ == "__main__":
    main()
