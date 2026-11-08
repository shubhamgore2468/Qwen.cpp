#pragma once
#include "tensor.h"
#include "../../kv/paged_kv_cache.h"
#include "../../engine/sequence.h"

Tensor linear(const Tensor& x, const Tensor& weights);

Tensor rms_norm(
    const Tensor& x,
    const Tensor& weights,
    float eps
    );

Tensor embedding(
    const std::vector<int>& token_ids,
    const Tensor& weight
    );
Tensor reshape_heads(
    const Tensor& x,
    size_t num_heads,
    size_t head_dim
);

Tensor apply_rope(
    const Tensor& x,
    float theta,
    size_t start_pos = 0
);

Tensor apply_rope_batch(
    const Tensor& x,
    float theta,
    const std::vector<size_t>& positions
);

Tensor causal_gqa_attention(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v
);

Tensor merge_heads(const Tensor& x);

Tensor add(const Tensor& a, const Tensor& b);

Tensor silu(const Tensor& x);

Tensor multiply(const Tensor& a, const Tensor& b);

Tensor paged_gqa_attn(
    const Tensor& q,
    const PagedKVCache& cache,
    const Sequence& seq,
    size_t layer_idx,
    size_t start_pos
);

Tensor paged_gqa_attn_batch(
    const Tensor& q,
    const PagedKVCache& cache,
    const std::vector<Sequence*>& seqs,
    size_t layer_idx,
    const std::vector<size_t>& positions
);
