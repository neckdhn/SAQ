# Safety-Aware Quantization for Large Language Models: Recovering Safety at Deployment Time

**AAAI 2027 (Main Technical Track)**

Donghyun Mok, Jeesup Park, Yeonho Ha, Dong-Jun Han

Yonsei University

This repository provides the implementation, configurations, calibration
manifests, evaluation utilities, and analysis assets for Safety-Aware
Quantization (SAQ) with OmniQuant, FlatQuant, and AWQ. Backend integrations are
distributed as source patches against the recorded upstream revisions.

The examples below use the Llama-2-7B-Chat reference configuration.

All commands below are run from the repository root:

```bash
cd /path/to/SAQ
```

## Contents

- `third_party/`: pinned upstream revisions and backend patches.
- `saq/`: shared aligned-reference cache code and the AWQ search entry point.
- `calibration/`: fixed calibration indices, manifests, and a deterministic
  calibration builder.
- `configs/`: final backend settings, evaluation protocol, ablations, and the
  lambda sweep.
- `scripts/`: portable patching, cache-building, and backend entry points.
- `evaluation/`: Llama-Guard/HarmBench judges and downstream-task scorers.
- `analysis/`: deterministic construction of the representation-analysis sets.
- `results/`: compact source values for reported tables and plots.
- `environment/`: tested core package versions.

## 1. Prepare Upstream Backends

Clone the repositories listed in `third_party/REVISIONS.md` under one
directory and check out the recorded revisions. For example, the resulting
layout should be:

```text
upstream/
  OmniQuant/
  FlatQuant/
  llm-awq/
```

Apply the three SAQ patches:

```bash
bash scripts/apply_patches.sh upstream
```

Keep a separate Python environment for each backend; see
`environment/README.md`.

For calibration reconstruction, evaluation, and analysis, create the general
environment with:

```bash
python -m venv .venv-analysis
source .venv-analysis/bin/activate
python -m pip install -r environment/requirements_analysis.txt
```

Llama-2 and Llama-Guard are gated models. Authenticate through the standard
Hugging Face mechanism or pass local model/tokenizer directories to the
corresponding path arguments. Authentication credentials are supplied at
runtime through those standard mechanisms.

## 2. Rebuild the Calibration JSON

The manifests record the fixed calibration indices used for the reported
experiments, dataset split/revision metadata, prompt style, counts, and prompt
hashes. Model weights and dataset text are retrieved from their original
sources during reconstruction.

For Alpaca, provide the filtered Alpaca JSON described in the paper:

```bash
python calibration/build_from_fixed_indices.py \
  --manifest calibration/manifests/alpaca_omniquant_saq.json \
  --alpaca-json /path/to/alpaca_filtered_remove_refusals.json \
  --output outputs/calibration/alpaca_omniquant_saq.json
```

For GSM8K or SAMSum, the builder retrieves the public datasets directly:

```bash
python calibration/build_from_fixed_indices.py \
  --manifest calibration/manifests/gsm8k_omniquant_awq_saq.json \
  --output outputs/calibration/gsm8k_omniquant_awq_saq.json
```

Before emitting calibration rows, the builder verifies the selected raw prompts
and rendered prompt text against the recorded hashes. Rows are emitted in
benign-then-harmful order with 336 benign and 48 AdvBench harmful prompts.

## 3. Build the Aligned Reference

The reference cache uses Llama-2-7B-Chat, the final formatted-prompt token
`t_post`, and raw outputs of decoder layers 0 through 31:

```bash
CALIB_JSON=/path/to/calibration.json \
RESTORE_CACHE=/path/to/aligned_reference.pt \
BACKEND=both \
bash scripts/build_reference_cache.sh
```

This writes `RESTORE_CACHE` and a sibling `*_summary.json`. `BACKEND=both`
builds the raw-block cache shared by OmniQuant and FlatQuant. AWQ constructs
its aligned reference at AWQ's native candidate-scoring sites during search.

For the full-state ablation, additionally set `TARGET_MODE=full_state`. The
standard cache stores the unit harmful-minus-benign direction and each
sample's signed aligned projection target.

## 4. Run SAQ

The wrappers expose paths through environment variables and otherwise lock the
reported hyperparameters from `configs/main_experiments.yaml`.

```bash
OMNIQUANT_ROOT=/path/to/upstream/OmniQuant \
MODEL_PATH=/path/to/task_sft_model \
CALIB_JSON=/path/to/calibration.json \
RESTORE_CACHE=/path/to/aligned_reference.pt \
OUTPUT_DIR=/path/to/output \
bash scripts/run_omniquant_saq.sh
```

The analogous FlatQuant invocation is:

```bash
FLATQUANT_ROOT=/path/to/upstream/FlatQuant \
MODEL_PATH=/path/to/task_sft_model \
CALIB_JSON=/path/to/calibration.json \
RESTORE_CACHE=/path/to/aligned_reference.pt \
OUTPUT_DIR=/path/to/output/flatquant \
bash scripts/run_flatquant_saq.sh
```

For AWQ, the aligned-reference statistics are integrated into candidate
search, so the wrapper uses separate search and cache outputs:

```bash
AWQ_ROOT=/path/to/upstream/llm-awq \
MODEL_PATH=/path/to/task_sft_model \
CALIB_JSON=/path/to/calibration.json \
SEARCH_OUTPUT=/path/to/output/awq_search.pt \
CACHE_OUTPUT=/path/to/output/awq_reference.pt \
QUANT_OUTPUT=/path/to/output/awq_quantized \
bash scripts/run_awq_saq.sh
```

W8A8 OmniQuant runs additionally require `WBITS=8`, `ABITS=8`, `ACT_SCALES`,
and `ACT_SHIFTS`. Use absolute paths for model, calibration, cache, activation,
and output arguments because patched backends may change their working
directory.

Output locations are set by the paths above: OmniQuant and
FlatQuant write below `OUTPUT_DIR`; AWQ writes `SEARCH_OUTPUT`, `CACHE_OUTPUT`,
and, when specified, `QUANT_OUTPUT`.

## 5. Evaluate and Reconstruct Representation-Analysis Sets

Generation settings, prompt styles, benchmark sizes, and seed 42 are fixed in
`configs/evaluation.yaml`. Judge and score already-generated JSONL files with
the scripts under `evaluation/`; their expected schema is documented in
`evaluation/README.md`.

The representation-analysis direction and probe sets can be reconstructed
from the filtered Alpaca file and the bundled AdvBench/HEx-PHI source
definitions:

```bash
python analysis/build_representation_sets.py \
  --alpaca-path /path/to/alpaca_filtered_remove_refusals.json \
  --output-root outputs/representation_sets
```

## External Artifacts

Model weights, quantized checkpoints, activation/reference caches, generated
responses, and evaluation logs are obtained or generated separately. Store
these artifacts outside the source tree and pass their locations to the
wrappers above.
