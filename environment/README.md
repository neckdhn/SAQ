# Environments

The PTQ backends have mutually incompatible dependency pins. Create one
environment per upstream backend from its own requirements, then align the
core versions with `tested_versions.yaml`. Use `requirements_analysis.txt`
for calibration reconstruction, judging, scoring, and dataset preparation.

Model and dataset downloads follow their original licenses. Llama-2 and
Llama-Guard require Hugging Face access approval. CUDA versions may be changed
to match the host driver; the listed Python/package versions are the tested
software stack.

Install the general analysis environment from the supplementary-code root:

```bash
python -m venv .venv-analysis
source .venv-analysis/bin/activate
python -m pip install -r environment/requirements_analysis.txt
```

The `bitsandbytes` dependency is needed only when a judge is launched with
`--load-in-4bit`. Backend environments should otherwise be installed from the
corresponding upstream repository before applying the released patch.
