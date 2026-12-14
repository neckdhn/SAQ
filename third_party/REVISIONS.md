# Upstream Revisions

Clone each upstream repository at the revision below, then run
`scripts/apply_patches.sh`.

| Directory | Repository | Revision |
| --- | --- | --- |
| `OmniQuant` | https://github.com/OpenGVLab/OmniQuant.git | `feffe8ea87d80f7bb57b6e25e7cff9dc950fcc14` |
| `FlatQuant` | https://github.com/ruikangliu/FlatQuant.git | `9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1` |
| `llm-awq` | https://github.com/mit-han-lab/llm-awq | `d6e797a42b9ef7778de8ee2352116e0f48a78d61` |

The three patches implement SAQ at each backend's native calibration site.
