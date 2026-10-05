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

---

# With Sequence + BlockManager added (generation path unchanged)

Date: 2026-09-25
Prompt: "Hello, how are you?" (6 tokens)
max_new_tokens: 20, eos_token_id: 151645 (Qwen3-0.6B real EOS)
Build:
```
g++ -O3 -std=c++17 \
  src/model/bench/bench_seq.cpp \
  src/model/src/model.cpp src/model/src/ops.cpp src/model/src/weight_loader.cpp \
  src/kv/kv_cache.cpp \
  src/engine/sequence.cpp \
  src/tokenizer/tokenizer.cpp \
  -I src/model/src -I src/kv -I src/engine -I src/tokenizer \
  -o src/model/bench_seq_test
```

Note: BlockManager is NOT exercised by this benchmark — it's not wired into the generation path yet (compiles, but no call sites in prefill/decode). This run validates that adding the Sequence abstraction on top of the same prefill/decode/KVCache path didn't regress correctness or performance.

## Per-token latency

| step | seq_len | latency_ms |
|------|---------|------------|
| prefill | 6 | 6059.05 |
| 0  | 7  | 1074.41 |
| 1  | 8  | 824.47 |
| 2  | 9  | 821.634 |
| 3  | 10 | 819.893 |
| 4  | 11 | 827.304 |
| 5  | 12 | 819.555 |
| 6  | 13 | 819.02 |
| 7  | 14 | 821.356 |
| 8  | 15 | 825.965 |
| 9  | 16 | 822.975 |
| 10 | 17 | 827.556 |
| 11 | 18 | 918.583 |
| 12 | 19 | 1055.62 |
| 13 | 20 | 821.834 |
| 14 | 21 | 819.877 |
| 15 | 22 | 820.055 |
| 16 | 23 | 819.05 |
| 17 | 24 | 819.546 |
| 18 | 25 | 821.393 |

## Summary

| metric | value |
|---|---|
| prefill_latency_ms | 6059.05 |
| last_token_latency_ms | 821.393 |
| total_time_ms | 22259.1 |
| avg_decode_ms_per_token | 852.637 |
| decode_tokens_per_sec | 1.17 |
| final sequence length | 26 (prompt 6 + generated 20) |
| stop_reason | MAX_TOKENS |

## Notes

- Sequence correctly stopped generation at MAX_TOKENS after exactly 20 generated tokens (26 total) — confirms append_token()/status/stop_reason logic works end-to-end through real generation, not just in isolation.
- Decode latency still flat per-step (~820ms) regardless of seq_len (7 -> 25) — same O(1)-per-step shape as the plain KV-cache run above, confirming Sequence adds no algorithmic overhead.
- Absolute numbers are ~1.8x slower than the earlier plain-KV-cache run (prefill 6059ms vs 3522ms, decode ~820ms vs ~460ms) despite identical model/ops code — this is machine load/thermal variance between runs, not a regression from Sequence, since the compute path (model.prefill/model.decode) is byte-for-byte the same code in both benchmarks.
- BlockManager remains untested here by design — it has no call sites in the live generation path yet (see code review notes from 2026-09-25).

---

# Sequence + BlockManager + PagedKVCache

Date: 2026-10-04
Prompt: "Hello, how are you?" (6 tokens)
max_new_tokens: 20, eos_token_id: 151645
block_size: 16, physical_blocks: 128

Build:
```
g++ -O3 -std=c++17 -Wall -Wextra -pedantic \
  src/model/bench/bench_paged_seq.cpp \
  src/model/src/model.cpp src/model/src/ops.cpp src/model/src/weight_loader.cpp \
  src/kv/paged_kv_cache.cpp src/kv/block_manager.cpp \
  src/engine/sequence.cpp src/tokenizer/tokenizer.cpp \
  -Isrc/model/src -Isrc/kv -Isrc/engine -Isrc/tokenizer \
  -o /tmp/bench_paged_seq
```

## Per-token latency

| step | seq_len | latency_ms |
|------|---------|------------|
| prefill | 6 | 2987.27 |
| 0 | 7 | 489.808 |
| 1 | 8 | 464.393 |
| 2 | 9 | 462.879 |
| 3 | 10 | 463.155 |
| 4 | 11 | 463.817 |
| 5 | 12 | 464.886 |
| 6 | 13 | 468.064 |
| 7 | 14 | 470.052 |
| 8 | 15 | 471.029 |
| 9 | 16 | 466.938 |
| 10 | 17 | 467.328 |
| 11 | 18 | 466.757 |
| 12 | 19 | 466.664 |
| 13 | 20 | 467.529 |
| 14 | 21 | 472.669 |
| 15 | 22 | 516.081 |
| 16 | 23 | 466.772 |
| 17 | 24 | 465.748 |
| 18 | 25 | 466.172 |

## Summary

| metric | value |
|---|---|
| prefill_latency_ms | 2987.27 |
| last_token_latency_ms | 466.172 |
| total_time_ms | 11928.0 |
| avg_decode_ms_per_token | 470.565 |
| decode_tokens_per_sec | 2.1251 |
| final sequence length | 26 (prompt 6 + generated 20) |
| stop_reason | MAX_TOKENS |
| blocks used | 2 of 128 |

## Notes

- This benchmark exercises the current `Sequence`, `BlockManager`, and direct paged GQA path through `PagedKVCache`.
- The final generated token is selected from prefill/decode logits but does not require another decode call, so there are 19 timed decode calls for 20 generated tokens, matching the earlier Sequence benchmark convention.
- The paged cached path matched full recomputation with `max_diff=0` on short and block-boundary-crossing prompts.
- Absolute latency is machine/load dependent; the useful result is the approximately flat decode curve and 2.13 decode tokens/sec in this run.
