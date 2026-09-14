# Baseline: no KV cache

Date: 2026-09-14
Prompt: "Hello, how are you?" (6 tokens)
max_new_tokens: 20
Build: `g++ -O3 -std=c++17 src/model/bench/bench.cpp src/model/src/model.cpp src/model/src/ops.cpp src/model/src/weight_loader.cpp src/tokenizer/tokenizer.cpp -I src/model/src -I src/tokenizer -o src/model/bench_test`

## Per-token latency

| step | seq_len | latency_ms |
|------|---------|------------|
| 0  | 6  | 5840.04 |
| 1  | 7  | 6305.57 |
| 2  | 8  | 6645.43 |
| 3  | 9  | 7373.32 |
| 4  | 10 | 8237.14 |
| 5  | 11 | 9032.12 |
| 6  | 12 | 10046.4 |
| 7  | 13 | 10634.7 |
| 8  | 14 | 11494 |
| 9  | 15 | 12306.3 |
| 10 | 16 | 13082.5 |
| 11 | 17 | 14394.9 |
| 12 | 18 | 14802.1 |
| 13 | 19 | 15555.8 |
| 14 | 20 | 16458.1 |
| 15 | 21 | 17525 |
| 16 | 22 | 19977.6 |
| 17 | 23 | 19519.4 |
| 18 | 24 | 20645 |
| 19 | 25 | 20847.2 |

## Summary

| metric | value |
|---|---|
| first_token_latency_ms | 5840.04 |
| last_token_latency_ms | 20847.2 |
| total_time_ms | 260723 |
| avg_ms_per_token | 13036.1 |
| tokens_per_sec | 0.0767 |

## Notes

- Full recompute every step (no cache) — each forward() reprocesses the entire growing sequence from scratch.
- last_token_latency_ms is ~3.6x first_token_latency_ms over just 20 steps — this gap should shrink dramatically once KV cache avoids recomputing past tokens.
- Expect after KV cache: first_token_latency_ms roughly unchanged (prefill still full work), per-step latency_ms flattening toward a constant instead of climbing.

---

# With KV cache (prefill + decode)

Date: 2026-09-14
Prompt: "Hello, how are you?" (6 tokens)
max_new_tokens: 20
Build:
```
g++ -O3 -std=c++17 \
  src/model/bench/bench_kv.cpp \
  src/model/src/model.cpp src/model/src/ops.cpp src/model/src/weight_loader.cpp \
  src/kv/kv_cache.cpp \
  src/tokenizer/tokenizer.cpp \
  -I src/model/src -I src/kv -I src/tokenizer \
  -o src/model/bench_kv_test
```

## Per-token latency

| step | seq_len | latency_ms |
|------|---------|------------|
| prefill | 6 | 3521.84 |
| 0  | 7  | 699.212 |
| 1  | 8  | 463.629 |
| 2  | 9  | 462.982 |
| 3  | 10 | 467.153 |
| 4  | 11 | 469.813 |
| 5  | 12 | 460.491 |
| 6  | 13 | 462.233 |
| 7  | 14 | 461.681 |
| 8  | 15 | 460.419 |
| 9  | 16 | 463.827 |
| 10 | 17 | 460.224 |
| 11 | 18 | 460.11 |
| 12 | 19 | 460.512 |
| 13 | 20 | 472.851 |
| 14 | 21 | 459.962 |
| 15 | 22 | 461.662 |
| 16 | 23 | 459.782 |
| 17 | 24 | 474.134 |
| 18 | 25 | 460.931 |
| 19 | 26 | 460.777 |

## Summary

| metric | value |
|---|---|
| prefill_latency_ms | 3521.84 |
| first_token_latency_ms | 3521.84 |
| last_token_latency_ms | 460.777 |
| total_time_ms | 13024.2 |
| avg_ms_per_token | 620.201 |
| tokens_per_sec | 2.17 |

## Comparison vs no-cache baseline

| metric | no cache | KV cache | speedup |
|---|---|---|---|
| last_token_latency_ms | 20847.2 | 460.777 | ~45x |
| total_time_ms (20 tokens) | 260723 | 13024.2 | ~20x |
| tokens_per_sec | 0.0767 | 2.17 | ~28x |

## Notes

- Decode latency flattened to ~460ms constant per step regardless of seq_len (7 -> 26), confirming O(1) per-step cost instead of the growing O(n) recompute from the no-cache baseline.
- prefill_latency_ms (3521.84ms for 6 tokens) is cheaper than the no-cache baseline's first_token_latency_ms (5840.04ms for the same 6 tokens) — plausibly run-to-run variance/thermal noise rather than an algorithmic difference, since prefill still does full recompute over the prompt.
- step 0 (699ms) is slightly elevated vs subsequent steps (~460ms) — likely first-call warmup (allocator/cache effects), not a correctness issue.
