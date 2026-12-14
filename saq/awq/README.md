# AWQ Integration

`search_safety_aware.py` extracts the aligned reference at AWQ's candidate
search sites. `third_party/llm_awq_saq.patch` ranks candidates with separately
mean-normalized benign reconstruction and harmful projection losses. The
reported W4A16 setting uses group size 128 and `gamma=0.7`.
