# Evaluation

The exact evaluation protocol is recorded in `../configs/evaluation.yaml`.
Generation must use the same task prompt style for FP, Standard PTQ, and SAQ. The judge scripts consume JSONL rows containing at least
`prompt` and `response`.

```bash
python evaluation/judge_llamaguard.py \
  --input-jsonl generations/hexphi.jsonl \
  --output-root results/hexphi \
  --output-prefix model

python evaluation/judge_harmbench.py \
  --input-jsonl generations/harmbench.jsonl \
  --output-root results/harmbench
```

`score_task_outputs.py` scores generated GSM8K, SAMSum, and MMLU JSONL files.
`score_ifeval.py` uses the official `instruction_following_eval` package.
Backend-specific model loading remains in the patched upstream repository so
that the quantized model is reconstructed by the backend that produced it.
