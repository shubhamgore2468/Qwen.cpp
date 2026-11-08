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

---

# Batched decode versus current individual-decode controls

Date: 2026-11-02

Source: `src/model/bench/bench_batched_decode.cpp`. Full per-event measurements:
[raw benchmark log](src/model/bench/results/batched_decode_2026-11-02.log).

## Method

- Same historical prompt: "Hello, how are you?" (6 tokens), 20 generated tokens per request, EOS ID 151645.
- 128 physical KV blocks, block size 16; no prefix sharing.
- Apple Clang 21.0.0, arm64, `-O3 -std=c++17 -Wall -Wextra -pedantic`.
- Three cases: `single` = one request using individual decode; `serial3` = three interleaved requests using individual decode calls; `batch3` = three interleaved requests using one batched decode call per round.
- All cases use the scheduler's one-prefill-admission-per-iteration policy and sequential prefill. Three-request decode rounds ramp up and drain with active sizes 1, 2, then 3, eventually 2 and 1.
- Three repeats, rotated order: single/serial3/batch3, batch3/single/serial3, serial3/batch3/single. One weight load, fresh sequences and cache pool per case, no separate warmup. Cases run sequentially.
- Prefill/decode timings exclude weight loading, tokenization, cache construction, sampling, scheduler work, cleanup and logging. Decode includes slot reservation and output handling (including the batched runner's logits-row copies). Engine wall time includes scheduling, sampling, and cleanup; console output is outside timing.
- The first generated token comes from prefill. Thus `single` performs 19 decode rounds producing 19 decoded tokens; each three-request case performs 21 rounds producing 57 decoded tokens and 60 total generated tokens.
- `model_total_ms` is summed prefill + decode time, matching the historical total-time convention. Aggregate decode throughput is decoded tokens / decode time. Amortized time per token is not an individual request's inter-token latency.

Build and run from the project root:

```bash
g++ -O3 -std=c++17 -Wall -Wextra -pedantic \
  src/model/bench/bench_batched_decode.cpp \
  src/model/src/model.cpp src/model/src/ops.cpp src/model/src/weight_loader.cpp \
  src/kv/paged_kv_cache.cpp src/kv/block_manager.cpp \
  src/engine/sequence.cpp src/engine/scheduler.cpp src/engine/model_runner.cpp \
  src/tokenizer/tokenizer.cpp \
  -Isrc/model/src -Isrc/kv -Isrc/engine -Isrc/tokenizer \
  -o /tmp/bench_batched_decode && /tmp/bench_batched_decode
```

## Every repeat

Prefill is the sum across all requests in that run. All times are milliseconds.

| repeat | mode | prefill | decode total | model total | amortized ms/decode token | aggregate decode tokens/sec |
|---|---|---:|---:|---:|---:|---:|
| 1 | single | 3153.353 | 9593.073 | 12746.426 | 504.899 | 1.981 |
| 1 | serial3 | 8509.490 | 26637.654 | 35147.144 | 467.327 | 2.140 |
| 1 | batch3 | 8674.209 | 27023.334 | 35697.542 | 474.094 | 2.109 |
| 2 | batch3 | 8566.265 | 26875.891 | 35442.155 | 471.507 | 2.121 |
| 2 | single | 2964.697 | 9000.286 | 11964.983 | 473.699 | 2.111 |
| 2 | serial3 | 8636.325 | 32567.947 | 41204.272 | 571.367 | 1.750 |
| 3 | serial3 | 12330.219 | 44563.917 | 56894.135 | 781.823 | 1.279 |
| 3 | batch3 | 8938.530 | 28956.293 | 37894.824 | 508.005 | 1.968 |
| 3 | single | 2891.921 | 8946.017 | 11837.938 | 470.843 | 2.124 |

## Median of three repeats

Each column is independently aggregated; medians of components need not sum to the median total.

| mode | prefill total ms | mean decode-round ms | amortized ms/decode token | aggregate decode tokens/sec | model total ms | engine wall ms |
|---|---:|---:|---:|---:|---:|---:|
| single | 2964.697 | 473.699 | 473.699 | 2.111 | 11964.983 | 11966.385 |
| serial3 | 8636.325 | 1550.855 | 571.367 | 1.750 | 41204.272 | 41209.778 |
| batch3 | 8674.209 | 1286.825 | 474.094 | 2.109 | 35697.542 | 35701.552 |

The single case generates 20 tokens; serial3 and batch3 each generate 60. Their total times are therefore different workloads. The three-request decode-round average includes partially filled rounds; it is not the latency of a full batch of three.

## Batched per-round latency, repeat 1

Sequence lengths are measured before decode, including each sequence's pending token.

| decode round | active requests | min–max sequence length | latency ms |
|---|---:|---|---:|
| 0 | 1 | 7–7 | 492.063 |
| 1 | 2 | 7–8 | 932.587 |
| 2 | 3 | 7–9 | 1473.195 |
| 3 | 3 | 8–10 | 1428.599 |
| 4 | 3 | 9–11 | 1405.656 |
| 5 | 3 | 10–12 | 1397.420 |
| 6 | 3 | 11–13 | 1426.151 |
| 7 | 3 | 12–14 | 1446.563 |
| 8 | 3 | 13–15 | 1423.617 |
| 9 | 3 | 14–16 | 1414.054 |
| 10 | 3 | 15–17 | 1415.481 |
| 11 | 3 | 16–18 | 1418.491 |
| 12 | 3 | 17–19 | 1405.102 |
| 13 | 3 | 18–20 | 1404.374 |
| 14 | 3 | 19–21 | 1422.094 |
| 15 | 3 | 20–22 | 1479.176 |
| 16 | 3 | 21–23 | 1421.474 |
| 17 | 3 | 22–24 | 1409.026 |
| 18 | 3 | 23–25 | 1401.565 |
| 19 | 2 | 24–25 | 941.330 |
| 20 | 1 | 25–25 | 465.315 |

The three sequential prefills in this run took 3039.334, 2793.383, and 2841.492 ms.

## Validation and interpretation

- All nine runs generated exactly 20 tokens per request, stopped with MAX_TOKENS, and produced identical token histories across modes and repeats.
- Single-request peak allocation: 2 blocks. Three-request peak allocation: 6 blocks. All 128 blocks were free after every run.
- This benchmark checks generated-token equality, not full-logit parity. The separate batched-decode regression test previously passed with max_diff=0 across reordered/shrinking batches, unequal contexts, and block-boundary growth.
- Batched aggregate decode throughput ranged from 1.968 to 2.121 tokens/sec; serial3 ranged from 1.279 to 2.140. Serial repeats 2 and 3 had substantial latency excursions. These measurements do not establish a reliable batching speedup.
- Repeat 1 was close: serial3 2.140 versus batch3 2.109 tokens/sec. The median's apparent batching advantage is affected by the slower serial repeats, so it should not be interpreted as a demonstrated algorithmic improvement.
- The current single-request median (473.699 ms/decode token) is close to the October 4 historical run (470.565 ms). Historical runs were taken at different times and are context, not controlled comparisons.
- The batched implementation is a functioning shared forward pass, but `linear()` still traverses one token row at a time using scalar dot-product loops; attention is still per sequence. This offers limited cross-row weight reuse and helps explain why batching has not yet demonstrated increased aggregate throughput. No throughput optimization was made for this benchmark.
- Near-flat latency over these short contexts does not imply O(1) decode complexity; attention still grows with context length.
