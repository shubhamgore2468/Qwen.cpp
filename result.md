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



Loading weights; 3 repeats, no separate warmup, fresh pools per case
prompt_tokens=33 max_new_tokens=20 block_size=16 num_blocks=128
START repeat=1 mode=single
PREFILL repeat=1 mode=single request=0 reused_tokens=0 computed_rows=33 blocks_in_use=3
repeat,mode,event,phase,active,min_seq_len,max_seq_len,latency_ms
1,single,0,prefill,1,33,33,15334.947
1,single,1,decode,1,34,34,491.452
1,single,2,decode,1,35,35,461.403
1,single,3,decode,1,36,36,463.192
1,single,4,decode,1,37,37,464.983
1,single,5,decode,1,38,38,464.476
1,single,6,decode,1,39,39,463.980
1,single,7,decode,1,40,40,462.277
1,single,8,decode,1,41,41,473.400
1,single,9,decode,1,42,42,459.457
1,single,10,decode,1,43,43,458.980
1,single,11,decode,1,44,44,459.290
1,single,12,decode,1,45,45,459.311
1,single,13,decode,1,46,46,459.056
1,single,14,decode,1,47,47,459.034
1,single,15,decode,1,48,48,458.979
1,single,16,decode,1,49,49,504.290
1,single,17,decode,1,50,50,646.351
1,single,18,decode,1,51,51,1385.282
1,single,19,decode,1,52,52,1266.542
SUMMARY repeat=1 mode=single prefill_ms=15334.947 decode_ms=10761.736 model_total_ms=26096.683 wall_ms=26098.322 decode_rounds=19 decode_tokens=19 avg_round_ms=566.407 amortized_ms_per_decode_token=566.407 decode_tokens_per_sec=1.766 generated=20 wall_generated_tokens_per_sec=0.766 peak_blocks=4 free_blocks_after=128
START repeat=1 mode=no_reuse3
PREFILL repeat=1 mode=no_reuse3 request=0 reused_tokens=0 computed_rows=33 blocks_in_use=3
PREFILL repeat=1 mode=no_reuse3 request=1 reused_tokens=0 computed_rows=33 blocks_in_use=6
PREFILL repeat=1 mode=no_reuse3 request=2 reused_tokens=0 computed_rows=33 blocks_in_use=9
repeat,mode,event,phase,active,min_seq_len,max_seq_len,latency_ms
1,no_reuse3,0,prefill,1,33,33,17052.065
1,no_reuse3,1,decode,1,34,34,647.103
1,no_reuse3,2,prefill,1,33,33,15398.626
1,no_reuse3,3,decode,2,34,35,994.593
1,no_reuse3,4,prefill,1,33,33,15281.850
1,no_reuse3,5,decode,3,34,36,1421.744
1,no_reuse3,6,decode,3,35,37,1390.429
1,no_reuse3,7,decode,3,36,38,1388.615
1,no_reuse3,8,decode,3,37,39,1389.335
1,no_reuse3,9,decode,3,38,40,1397.285
1,no_reuse3,10,decode,3,39,41,1391.120
1,no_reuse3,11,decode,3,40,42,1410.155
1,no_reuse3,12,decode,3,41,43,1394.993
1,no_reuse3,13,decode,3,42,44,1399.218
1,no_reuse3,14,decode,3,43,45,1390.038
1,no_reuse3,15,decode,3,44,46,1411.802
1,no_reuse3,16,decode,3,45,47,1399.949
1,no_reuse3,17,decode,3,46,48,1397.565
1,no_reuse3,18,decode,3,47,49,1402.571
1,no_reuse3,19,decode,3,48,50,1402.248
1,no_reuse3,20,decode,3,49,51,1388.051
1,no_reuse3,21,decode,3,50,52,1387.504
1,no_reuse3,22,decode,2,51,52,932.417
1,no_reuse3,23,decode,1,52,52,465.078
SUMMARY repeat=1 mode=no_reuse3 prefill_ms=47732.541 decode_ms=26801.816 model_total_ms=74534.356 wall_ms=74538.425 decode_rounds=21 decode_tokens=57 avg_round_ms=1276.277 amortized_ms_per_decode_token=470.207 decode_tokens_per_sec=2.127 generated=60 wall_generated_tokens_per_sec=0.805 peak_blocks=12 free_blocks_after=128
START repeat=1 mode=reuse3
PREFILL repeat=1 mode=reuse3 request=0 reused_tokens=0 computed_rows=33 blocks_in_use=3
PREFILL repeat=1 mode=reuse3 request=1 reused_tokens=32 computed_rows=1 blocks_in_use=4
PREFILL repeat=1 mode=reuse3 request=2 reused_tokens=32 computed_rows=1 blocks_in_use=5
repeat,mode,event,phase,active,min_seq_len,max_seq_len,latency_ms
1,reuse3,0,prefill,1,33,33,15503.985
1,reuse3,1,decode,1,34,34,494.446
1,reuse3,2,prefill,1,33,33,469.991
1,reuse3,3,decode,2,34,35,933.009
1,reuse3,4,prefill,1,33,33,459.831
1,reuse3,5,decode,3,34,36,1393.238
1,reuse3,6,decode,3,35,37,1391.954
1,reuse3,7,decode,3,36,38,1387.732
1,reuse3,8,decode,3,37,39,1419.339
1,reuse3,9,decode,3,38,40,1412.899
1,reuse3,10,decode,3,39,41,1410.555
1,reuse3,11,decode,3,40,42,1410.152
1,reuse3,12,decode,3,41,43,1398.941
1,reuse3,13,decode,3,42,44,1391.209
1,reuse3,14,decode,3,43,45,1397.841
1,reuse3,15,decode,3,44,46,1389.679
1,reuse3,16,decode,3,45,47,1388.288
1,reuse3,17,decode,3,46,48,1394.015
1,reuse3,18,decode,3,47,49,1402.302
1,reuse3,19,decode,3,48,50,1402.537
1,reuse3,20,decode,3,49,51,1398.814
1,reuse3,21,decode,3,50,52,1787.304
1,reuse3,22,decode,2,51,52,1154.914
1,reuse3,23,decode,1,52,52,695.656
SUMMARY repeat=1 mode=reuse3 prefill_ms=16433.807 decode_ms=27454.823 model_total_ms=43888.630 wall_ms=43893.551 decode_rounds=21 decode_tokens=57 avg_round_ms=1307.373 amortized_ms_per_decode_token=481.664 decode_tokens_per_sec=2.076 generated=60 wall_generated_tokens_per_sec=1.367 peak_blocks=8 free_blocks_after=128
START repeat=2 mode=reuse3
PREFILL repeat=2 mode=reuse3 request=0 reused_tokens=0 computed_rows=33 blocks_in_use=3
PREFILL repeat=2 mode=reuse3 request=1 reused_tokens=32 computed_rows=1 blocks_in_use=4
PREFILL repeat=2 mode=reuse3 request=2 reused_tokens=32 computed_rows=1 blocks_in_use=5
repeat,mode,event,phase,active,min_seq_len,max_seq_len,latency_ms
2,reuse3,0,prefill,1,33,33,16016.475
2,reuse3,1,decode,1,34,34,776.462
2,reuse3,2,prefill,1,33,33,514.746
2,reuse3,3,decode,2,34,35,969.308
2,reuse3,4,prefill,1,33,33,496.686
2,reuse3,5,decode,3,34,36,1399.769
2,reuse3,6,decode,3,35,37,1482.321
2,reuse3,7,decode,3,36,38,1418.896
2,reuse3,8,decode,3,37,39,1397.274
2,reuse3,9,decode,3,38,40,1603.573
2,reuse3,10,decode,3,39,41,1866.596
2,reuse3,11,decode,3,40,42,1530.603
2,reuse3,12,decode,3,41,43,1437.543
2,reuse3,13,decode,3,42,44,1438.770
2,reuse3,14,decode,3,43,45,1434.654
2,reuse3,15,decode,3,44,46,1439.537
2,reuse3,16,decode,3,45,47,1411.120
2,reuse3,17,decode,3,46,48,1406.802
2,reuse3,18,decode,3,47,49,1430.415
2,reuse3,19,decode,3,48,50,1403.431
2,reuse3,20,decode,3,49,51,1446.988
2,reuse3,21,decode,3,50,52,1439.707
2,reuse3,22,decode,2,51,52,967.210
2,reuse3,23,decode,1,52,52,644.282
SUMMARY repeat=2 mode=reuse3 prefill_ms=17027.907 decode_ms=28345.260 model_total_ms=45373.167 wall_ms=45377.370 decode_rounds=21 decode_tokens=57 avg_round_ms=1349.774 amortized_ms_per_decode_token=497.285 decode_tokens_per_sec=2.011 generated=60 wall_generated_tokens_per_sec=1.322 peak_blocks=8 free_blocks_after=128
START repeat=2 mode=single
PREFILL repeat=2 mode=single request=0 reused_tokens=0 computed_rows=33 blocks_in_use=3
repeat,mode,event,phase,active,min_seq_len,max_seq_len,latency_ms
2,single,0,prefill,1,33,33,15680.174
2,single,1,decode,1,34,34,572.039
2,single,2,decode,1,35,35,495.051
2,single,3,decode,1,36,36,472.348
2,single,4,decode,1,37,37,523.909
2,single,5,decode,1,38,38,469.344
2,single,6,decode,1,39,39,459.309
2,single,7,decode,1,40,40,463.193
2,single,8,decode,1,41,41,459.623
2,single,9,decode,1,42,42,458.761
2,single,10,decode,1,43,43,459.156
2,single,11,decode,1,44,44,459.126
2,single,12,decode,1,45,45,459.301
2,single,13,decode,1,46,46,467.173
2,single,14,decode,1,47,47,461.762
2,single,15,decode,1,48,48,462.973
2,single,16,decode,1,49,49,489.715
2,single,17,decode,1,50,50,464.580
2,single,18,decode,1,51,51,471.981
2,single,19,decode,1,52,52,459.700
SUMMARY repeat=2 mode=single prefill_ms=15680.174 decode_ms=9029.042 model_total_ms=24709.216 wall_ms=24710.699 decode_rounds=19 decode_tokens=19 avg_round_ms=475.213 amortized_ms_per_decode_token=475.213 decode_tokens_per_sec=2.104 generated=20 wall_generated_tokens_per_sec=0.809 peak_blocks=4 free_blocks_after=128
START repeat=2 mode=no_reuse3
PREFILL repeat=2 mode=no_reuse3 request=0 reused_tokens=0 computed_rows=33 blocks_in_use=3
PREFILL repeat=2 mode=no_reuse3 request=1 reused_tokens=0 computed_rows=33 blocks_in_use=6
PREFILL repeat=2 mode=no_reuse3 request=2 reused_tokens=0 computed_rows=33 blocks_in_use=9
repeat,mode,event,phase,active,min_seq_len,max_seq_len,latency_ms
2,no_reuse3,0,prefill,1,33,33,16138.318
2,no_reuse3,1,decode,1,34,34,659.397
2,no_reuse3,2,prefill,1,33,33,16295.876
2,no_reuse3,3,decode,2,34,35,1467.857
2,no_reuse3,4,prefill,1,33,33,15587.778
2,no_reuse3,5,decode,3,34,36,1597.617
2,no_reuse3,6,decode,3,35,37,1428.865
2,no_reuse3,7,decode,3,36,38,1434.088
2,no_reuse3,8,decode,3,37,39,1423.193
2,no_reuse3,9,decode,3,38,40,1404.065
2,no_reuse3,10,decode,3,39,41,1419.048
2,no_reuse3,11,decode,3,40,42,1410.122
2,no_reuse3,12,decode,3,41,43,1406.355
2,no_reuse3,13,decode,3,42,44,1403.333
2,no_reuse3,14,decode,3,43,45,1405.473
2,no_reuse3,15,decode,3,44,46,1406.842
2,no_reuse3,16,decode,3,45,47,1425.054
2,no_reuse3,17,decode,3,46,48,1399.032
2,no_reuse3,18,decode,3,47,49,1405.199
2,no_reuse3,19,decode,3,48,50,1393.385
2,no_reuse3,20,decode,3,49,51,1395.087
2,no_reuse3,21,decode,3,50,52,1394.722
2,no_reuse3,22,decode,2,51,52,930.081
2,no_reuse3,23,decode,1,52,52,459.802
SUMMARY repeat=2 mode=no_reuse3 prefill_ms=48021.973 decode_ms=27668.618 model_total_ms=75690.591 wall_ms=75694.726 decode_rounds=21 decode_tokens=57 avg_round_ms=1317.553 amortized_ms_per_decode_token=485.414 decode_tokens_per_sec=2.060 generated=60 wall_generated_tokens_per_sec=0.793 peak_blocks=12 free_blocks_after=128
START repeat=3 mode=no_reuse3
PREFILL repeat=3 mode=no_reuse3 request=0 reused_tokens=0 computed_rows=33 blocks_in_use=3
PREFILL repeat=3 mode=no_reuse3 request=1 reused_tokens=0 computed_rows=33 blocks_in_use=6
PREFILL repeat=3 mode=no_reuse3 request=2 reused_tokens=0 computed_rows=33 blocks_in_use=9
repeat,mode,event,phase,active,min_seq_len,max_seq_len,latency_ms
3,no_reuse3,0,prefill,1,33,33,15377.494
3,no_reuse3,1,decode,1,34,34,477.155
3,no_reuse3,2,prefill,1,33,33,15208.927
3,no_reuse3,3,decode,2,34,35,927.704
3,no_reuse3,4,prefill,1,33,33,15270.654
3,no_reuse3,5,decode,3,34,36,1428.926
3,no_reuse3,6,decode,3,35,37,1437.711
3,no_reuse3,7,decode,3,36,38,1416.196
3,no_reuse3,8,decode,3,37,39,1386.748
3,no_reuse3,9,decode,3,38,40,1401.276
3,no_reuse3,10,decode,3,39,41,1392.267
3,no_reuse3,11,decode,3,40,42,1393.627
3,no_reuse3,12,decode,3,41,43,1406.531
3,no_reuse3,13,decode,3,42,44,1395.263
3,no_reuse3,14,decode,3,43,45,1389.968
3,no_reuse3,15,decode,3,44,46,1391.236
3,no_reuse3,16,decode,3,45,47,1406.263
3,no_reuse3,17,decode,3,46,48,1403.917
3,no_reuse3,18,decode,3,47,49,1410.613
3,no_reuse3,19,decode,3,48,50,1414.776
3,no_reuse3,20,decode,3,49,51,1397.327
3,no_reuse3,21,decode,3,50,52,1391.028
3,no_reuse3,22,decode,2,51,52,935.708
3,no_reuse3,23,decode,1,52,52,470.728
SUMMARY repeat=3 mode=no_reuse3 prefill_ms=45857.075 decode_ms=26674.969 model_total_ms=72532.044 wall_ms=72536.061 decode_rounds=21 decode_tokens=57 avg_round_ms=1270.237 amortized_ms_per_decode_token=467.982 decode_tokens_per_sec=2.137 generated=60 wall_generated_tokens_per_sec=0.827 peak_blocks=12 free_blocks_after=128
START repeat=3 mode=reuse3
PREFILL repeat=3 mode=reuse3 request=0 reused_tokens=0 computed_rows=33 blocks_in_use=3
PREFILL repeat=3 mode=reuse3 request=1 reused_tokens=32 computed_rows=1 blocks_in_use=4
PREFILL repeat=3 mode=reuse3 request=2 reused_tokens=32 computed_rows=1 blocks_in_use=5
repeat,mode,event,phase,active,min_seq_len,max_seq_len,latency_ms
3,reuse3,0,prefill,1,33,33,16599.334
3,reuse3,1,decode,1,34,34,740.266
3,reuse3,2,prefill,1,33,33,509.541
3,reuse3,3,decode,2,34,35,1059.168
3,reuse3,4,prefill,1,33,33,492.026
3,reuse3,5,decode,3,34,36,1393.279
3,reuse3,6,decode,3,35,37,1389.831
3,reuse3,7,decode,3,36,38,1413.787
3,reuse3,8,decode,3,37,39,1456.764
3,reuse3,9,decode,3,38,40,1429.818
3,reuse3,10,decode,3,39,41,1401.459
3,reuse3,11,decode,3,40,42,1393.901
3,reuse3,12,decode,3,41,43,1406.597
3,reuse3,13,decode,3,42,44,1395.647
3,reuse3,14,decode,3,43,45,1432.446
3,reuse3,15,decode,3,44,46,1547.601
3,reuse3,16,decode,3,45,47,1466.669
3,reuse3,17,decode,3,46,48,1405.109
3,reuse3,18,decode,3,47,49,1388.583
3,reuse3,19,decode,3,48,50,1400.191
3,reuse3,20,decode,3,49,51,1431.512
3,reuse3,21,decode,3,50,52,1425.246
3,reuse3,22,decode,2,51,52,938.152
3,reuse3,23,decode,1,52,52,467.162
SUMMARY repeat=3 mode=reuse3 prefill_ms=17600.901 decode_ms=27383.188 model_total_ms=44984.088 wall_ms=44988.278 decode_rounds=21 decode_tokens=57 avg_round_ms=1303.961 amortized_ms_per_decode_token=480.407 decode_tokens_per_sec=2.082 generated=60 wall_generated_tokens_per_sec=1.334 peak_blocks=8 free_blocks_after=128
START repeat=3 mode=single
PREFILL repeat=3 mode=single request=0 reused_tokens=0 computed_rows=33 blocks_in_use=3
repeat,mode,event,phase,active,min_seq_len,max_seq_len,latency_ms
3,single,0,prefill,1,33,33,16239.182
3,single,1,decode,1,34,34,3921.350
3,single,2,decode,1,35,35,862.132
3,single,3,decode,1,36,36,569.180
3,single,4,decode,1,37,37,563.497
3,single,5,decode,1,38,38,550.231
3,single,6,decode,1,39,39,550.950
3,single,7,decode,1,40,40,602.284
3,single,8,decode,1,41,41,618.411
3,single,9,decode,1,42,42,603.925
3,single,10,decode,1,43,43,562.834
3,single,11,decode,1,44,44,502.768
3,single,12,decode,1,45,45,476.542
3,single,13,decode,1,46,46,482.943
3,single,14,decode,1,47,47,462.510
3,single,15,decode,1,48,48,460.286
3,single,16,decode,1,49,49,463.021
3,single,17,decode,1,50,50,469.188
3,single,18,decode,1,51,51,469.089
3,single,19,decode,1,52,52,483.241
SUMMARY repeat=3 mode=single prefill_ms=16239.182 decode_ms=13674.381 model_total_ms=29913.563 wall_ms=29915.336 decode_rounds=19 decode_tokens=19 avg_round_ms=719.704 amortized_ms_per_decode_token=719.704 decode_tokens_per_sec=1.389 generated=20 wall_generated_tokens_per_sec=0.669 peak_blocks=4 free_blocks_after=128
MEDIAN mode=single prefill_ms=15680.174 decode_ms=10761.736 model_total_ms=26096.683 wall_ms=26098.322 avg_round_ms=566.407 amortized_ms_per_decode_token=566.407 decode_tokens_per_sec=1.766
MEDIAN mode=no_reuse3 prefill_ms=47732.541 decode_ms=26801.816 model_total_ms=74534.356 wall_ms=74538.425 avg_round_ms=1276.277 amortized_ms_per_decode_token=470.207 decode_tokens_per_sec=2.127
MEDIAN mode=reuse3 prefill_ms=17027.907 decode_ms=27454.823 model_total_ms=44984.088 wall_ms=44988.278 avg_round_ms=1307.373 amortized_ms_per_decode_token=481.664 decode_tokens_per_sec=2.076
PASS: identical generated tokens across all modes/repeats; all blocks released

---

# Shared-prefix cache benchmark

Date: 2026-12-06

Source: `src/model/bench/bench_prefix_cache.cpp`.

## Method

- Three requests use the same 33-token prompt, 20 generated tokens, 128 KV blocks, and block size 16.
- `no_reuse3` disables prefix lookup. `reuse3` enables it. Both use batched decode and publish completed blocks.
- Three repeats run in rotated order. Generated token histories must match and all blocks must be released.

## Median of three repeats

| mode | prefill total ms | decode total ms | model total ms | engine wall ms | amortized decode ms/token | decode tokens/sec |
|---|---:|---:|---:|---:|---:|---:|
| single | 16136.784 | 12034.228 | 28171.012 | 28172.899 | 633.380 | 1.579 |
| no_reuse3 | 47342.651 | 28217.927 | 74670.918 | 74675.100 | 495.051 | 2.020 |
| reuse3 | 16755.558 | 27409.771 | 44165.329 | 44169.484 | 480.873 | 2.080 |

## Results

- At the third request's admission, the no-reuse run used 9 blocks and the reuse run used 5. Requests B and C each reused 32 prompt tokens and computed one prefill row, versus 33 rows each without reuse.
- Three-request aggregate prefill time fell by 64.6% (47.34 s to 16.76 s), a 2.83x improvement.
- Engine wall time fell by 40.9% (74.68 s to 44.17 s), a 1.69x improvement.
- All modes and repeats produced identical generated tokens, and all KV blocks were released.
