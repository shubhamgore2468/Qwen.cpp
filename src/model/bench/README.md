# Direct paged attention parity test

This test needs no model weights. Run from the project root:

```bash
g++ -O3 -std=c++17 -Wall -Wextra -pedantic \
  src/model/bench/test_paged_attention.cpp src/model/src/ops.cpp \
  src/kv/paged_kv_cache.cpp src/engine/sequence.cpp \
  -Isrc/model/src -Isrc/kv -Isrc/engine \
  -o /tmp/test_paged_attention && /tmp/test_paged_attention
```

For the same query tensor, sequence and layer, compares
`paged_gqa_attn()` directly against
`causal_gqa_attention(q, cache.gather_keys(...), cache.gather_values(...))`.
The gathered K/V are also checked for exact equality with the source tensors.

Uses Qwen's 16 query heads, 8 KV heads and 128-dimensional heads; context
lengths 1, 15, 16, 17, 31, 32 and 33; block size 16; three independently
populated layers; contiguous and fragmented block tables; and deterministic
normal and large-score inputs. Checks full causal prefill, single-token decode,
and multi-token suffix queries (operator coverage, not runtime chunked prefill).
Unused blocks and tail slots contain NaNs to catch accidental reads.

All 252 attention comparisons must be finite and have maximum absolute
difference at most `1e-5`. Failures exit nonzero even when built with `NDEBUG`.

Verified on 2026-11-02 with the command above: 252 comparisons passed,
`worst_max_diff=0.000000e+00`.

# Batched decode regression test

Run from the project root with exported weights in `weights/`:

```bash
g++ -O3 -std=c++17 -Wall -Wextra -pedantic \
  src/model/bench/test_batched_decode.cpp \
  src/model/src/model.cpp src/model/src/ops.cpp src/model/src/weight_loader.cpp \
  src/kv/paged_kv_cache.cpp src/kv/block_manager.cpp \
  src/engine/sequence.cpp src/engine/scheduler.cpp src/engine/model_runner.cpp \
  -Isrc/model/src -Isrc/kv -Isrc/engine \
  -o /tmp/test_batched_decode && /tmp/test_batched_decode
```

The test compares batched decode against independent single-sequence decode
using the same weights, different physical block assignments, and initial
prompt lengths of 1, 15, and 16 tokens. It reorders the batch, crosses block
boundaries, and shrinks the batch as requests reach their generation limits.
Every logits row must be finite and agree within an absolute tolerance of
`1e-5`; greedy tokens and final token histories must match exactly.

It also checks per-row RoPE against the original single-sequence implementation,
empty runner batches, duplicate scheduler registration, invalid decode requests,
unchanged allocator state after rejected batches, and complete block cleanup.

This is a correctness test, not a throughput benchmark. Prefill remains
sequential; projections and MLPs use batched rows during decode, while attention
uses the existing per-sequence paged implementation.

# Decode benchmark

Run from the project root:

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

Uses the historical prompt `Hello, how are you?`, 20 generated tokens per
request, 128 physical blocks and block size 16. It measures one sequence,
three interleaved sequences using individual decode calls, and three sequences
using batched decode. All cases use the same scheduler admission policy;
prefill is sequential. Each case runs three times with rotated case order,
fresh sequences and cache pools, shared loaded weights, and no separate warmup.

Model timings exclude loading, tokenization, pool construction, sampling,
scheduling, cleanup and logging. Decode timing includes slot allocation and
result handling, including the batched runner's logits-row copies. Engine wall
time additionally includes sampling, scheduling and cleanup, but not logging.
The first generated token comes from prefill, so there are 19 decoded tokens
per request. Aggregate decode throughput is decoded tokens divided by total
decode time. Amortized time per token is not per-request latency: one full
three-request decode round emits three tokens. Scheduling introduces partially
filled rounds at the beginning and end of each three-request run.

The benchmark verifies matching generated token histories across every case
and repeat, the requested generation limits, and complete block cleanup.
See `result.md` at the project root for recorded measurements.
