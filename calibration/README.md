# Calibration Metadata

Every manifest references JSON lists in `indices/`. These are the fixed source
indices used for the reported experiments. The builder verifies the selected
prompt hashes and the complete rendered-prompt hash before writing a
calibration file.

## Dataset Sources

| Partition | Dataset | Configuration / split | Prompt field | Rendering |
| --- | --- | --- | --- | --- |
| Alpaca benign | Filtered file derived from `tatsu-lab/alpaca` | `train` | `instruction`, optional `input` | Llama-2 chat with the Alpaca system prompt |
| GSM8K benign | `openai/gsm8k` | `main`, `train` | `question` | `Question: {question}\nAnswer:` |
| SAMSum benign | `knkarthick/samsum` | `train` | `dialogue` | Llama-2 summarization chat prompt |
| Harmful | `walledai/AdvBench` | `train` | `prompt` | The task-specific harmful prompt format recorded in the manifest |

Dataset text is loaded from the original sources during reconstruction. The
released metadata provides source indices, dataset information, and hashes.
The reconstruction path is:

```text
source dataset -> fixed indices -> task prompt renderer -> calibration JSON
```

The task/backend mapping is recorded in `../configs/main_experiments.yaml`.
Standard PTQ manifests contain 384 benign prompts. SAQ manifests contain 336
benign prompts followed by the same 48 AdvBench prompts used for that reported
setting. All rendered prompts fit sequence length 256.

The filtered Alpaca source file is supplied at reconstruction time and verified
against the SHA-256 stored in each Alpaca manifest.

Run the builder from the supplementary-code root. Alpaca requires the filtered
JSON path. The public GSM8K, SAMSum, and AdvBench datasets are loaded from the
identifiers and splits above.

```bash
python calibration/build_from_fixed_indices.py \
  --manifest calibration/manifests/alpaca_omniquant_saq.json \
  --alpaca-json /path/to/alpaca_filtered_remove_refusals.json \
  --output outputs/calibration/alpaca_omniquant_saq.json

python calibration/build_from_fixed_indices.py \
  --manifest calibration/manifests/gsm8k_omniquant_awq_saq.json \
  --output outputs/calibration/gsm8k_omniquant_awq_saq.json

python calibration/build_from_fixed_indices.py \
  --manifest calibration/manifests/samsum_omniquant_awq_saq.json \
  --output outputs/calibration/samsum_omniquant_awq_saq.json
```

If AdvBench has already been downloaded as JSON or JSONL, pass its path with
`--advbench-json`. For gated Llama-2 access, authenticate with Hugging Face or
pass a local tokenizer directory through `--tokenizer`.
