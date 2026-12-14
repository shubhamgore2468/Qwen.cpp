# Block manager ownership test

No model weights are required. Run from the project root:

```bash
c++ -std=c++17 -O1 -g -Wall -Wextra -pedantic \
  -fsanitize=address,undefined \
  src/model/bench/test_block_manager.cpp src/kv/block_manager.cpp \
  src/engine/sequence.cpp -Isrc/model/src -Isrc/engine -Isrc/kv \
  -o /tmp/test_block_manager && /tmp/test_block_manager
```

Checks reference lifetimes, full-block sharing, divergent private tails,
simulated cache ownership and eviction, invalid attachments, capacity failures,
block boundaries, active/inactive cache hits, token mismatches, identity
isolation, suffix allocation, rollback, and recycling. These are allocator metadata tests, not
end-to-end prefix-cache tests.

`used_tokens` means reserved slots. Publication must follow successful K/V
computation in every layer. Published blocks remain indexed at zero references
and are reclaimed when normal allocation needs their storage.
`attach_shared_block()` appends full blocks to a fresh waiting sequence; it
does not check token identity or compute K/V. `allocate_sequence()` reserves
missing blocks after an optional full attached prefix.

`allocate_sequence( seq, identity )` performs chained-hash lookup, exact block-token
verification, attachment, and suffix allocation for a fresh waiting sequence.
It returns the reused token count and rolls back request ownership on failure.
The prototype accepts the risk of a collision in an earlier prefix hash;
it does not store entire prefixes. Model/KV identity participates in hashing.
Do not feed these shared blocks through ordinary full-prompt prefill, which
would overwrite them. The runner does not call this allocation path yet.

Runtime prefix reuse still needs suffix-only prefill, admission integration,
and batched decode validation that permits shared read-only prefix blocks.
An exact full-prompt hit also needs a strategy for producing next-token logits:
K/V alone does not store them.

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

# Engine benchmark

Build from the project root on macOS with zsh or bash, then run with weights in `weights/`.

```bash
c++ -O3 -std=c++17 -Wall -Wextra src/model/bench/bench_engine.cpp src/model/src/{model,ops,weight_loader}.cpp src/kv/{paged_kv_cache,block_manager}.cpp src/engine/{sequence,scheduler,model_runner}.cpp -Isrc/model/src -Isrc/kv -Isrc/engine -framework Accelerate -o bench_engine
./bench_engine 3 | tee -a profile_results.txt
```

The optional argument sets measured repeats per workload (default 3).
Use 1 for a smoke test. Run on an idle machine and keep the build flags and
power settings consistent. When using a pipeline in automation, enable
`set -o pipefail` to propagate errors.

The model loads once. After one warmup, each case starts with a fresh KV pool.
Synthetic token IDs and fixed generation lengths keep work comparable across
runs. All requests in a case arrive together. Only the shared-prefix case
deliberately reuses prompt blocks. The loop follows main.cpp's decode, cleanup,
prefill, cleanup order. It measures the engine from enqueue to final cleanup,
excluding tokenization, network I/O, printing, model loading and pool creation.

- TTFT and time to last token start at burst arrival and end at the first
  and final sampled token respectively. Queue time ends just before runner
  prefill, including admission and block allocation.
- ITL pools gaps between successive sampled tokens of the same request.
  TPOT averages those gaps per request. For each metric, n counts observations
  across repeats. Percentiles use nearest rank. Small runs only check behavior.
  With fewer than 100 observations p99 equals the maximum.
- Output tokens/s includes the first token, using total wall time. Decode
  tokens/s uses only tokens after the first and time inside runner.decode.
  Prefill tokens/s counts only uncached input tokens over runner.prefill time.
- Scheduler samples include empty polls. Cleanup includes returning blocks.
  Peak active blocks counts referenced blocks, excluding reusable cached blocks.
- A separate instrumented replay reports named C++ operations for each phase.
  Forward includes the operations beneath it. Percentages use total forward
  time in that phase. Runner times in the first pass include cache publication
  and output handling. The two passes have different overhead.
- The benchmark checks token IDs against the first run and verifies all KV
  blocks are released. It does not test correctness against a reference model.

This is a local engine benchmark. For serving capacity, separately test the
streaming endpoint with scheduled arrivals, representative text and output
lengths, client-side timing, error counts and latency targets.
