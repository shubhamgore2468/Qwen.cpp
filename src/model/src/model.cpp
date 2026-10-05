#include "model.h"
#include "ops.h"
#include "../../kv/paged_kv_cache.h"
#include "../../kv/block_manager.h"
#include "../../engine/sequence.h"

#include <utility>
#include <stdexcept>

Qwen3Model::Qwen3Model(Qwen3Weights weights)
  : weights_(std::move(weights)) {}

Tensor Qwen3Model::prefill(
     Sequence& seq,
     BlockManager& blocks,
     PagedKVCache& cache
  ) {

  blocks.allocate_sequence(seq);

  return forward(
      seq.tokens(),
      seq,
      blocks,
      cache,
      true
      );
}

Tensor Qwen3Model::decode(
    Sequence& seq,
    BlockManager& blocks,
    PagedKVCache& cache

    ) {

  blocks.append_slot(seq);

  return forward(
      {seq.last_token()},
      seq,
      blocks,
      cache,
      false
      );
}

Tensor Qwen3Model::forward(
    const std::vector<int>& token_ids,
    Sequence& seq,
    BlockManager& blocks,
    PagedKVCache& cache,
    bool is_prefill)
{
  if (weights_.layers.size() != QwenConfig::num_layers) {
    throw std::runtime_error("layer count mismatch: weights vs QwenConfig");
  }

  const size_t block_size = blocks.block_size();
  const size_t start_pos  = is_prefill ? 0 : seq.length() - 1;
  const auto&  block_table = seq.block_table();

  Tensor x = embedding(token_ids, weights_.token_embeddings);   // [T, H]

  for (size_t layer_idx = 0; layer_idx < weights_.layers.size(); ++layer_idx) {
    const auto& layer = weights_.layers[layer_idx];

    // ---------- Attention block ----------
    Tensor h = rms_norm(x, layer.input_norm, QwenConfig::rms_eps);

    Tensor q = linear(h, layer.q_proj);
    Tensor k = linear(h, layer.k_proj);
    Tensor v = linear(h, layer.v_proj);

    q = reshape_heads(q, QwenConfig::num_heads,    QwenConfig::head_dim);
    k = reshape_heads(k, QwenConfig::num_kv_heads, QwenConfig::head_dim);
    v = reshape_heads(v, QwenConfig::num_kv_heads, QwenConfig::head_dim);

    // Qwen3 QK-norm, then positional rotation (Q and K only)
    q = rms_norm(q, layer.q_norm, QwenConfig::rms_eps);
    k = rms_norm(k, layer.k_norm, QwenConfig::rms_eps);
    q = apply_rope(q, QwenConfig::rope_theta, start_pos);
    k = apply_rope(k, QwenConfig::rope_theta, start_pos);

    // Save new K/V into the paged cache BEFORE attending
    for (size_t i = 0; i < token_ids.size(); ++i) {
      const size_t pos            = start_pos + i;
      const size_t physical_block = block_table[pos / block_size];
      const size_t slot           = pos % block_size;
      cache.write_token(layer_idx, physical_block, slot, k, v, i);
    }

    Tensor attn = paged_gqa_attn(q, cache, seq, layer_idx, start_pos);
    attn = merge_heads(attn);
    attn = linear(attn, layer.o_proj);
    x = add(x, attn);                                   // residual

    // ---------- MLP block (SwiGLU) ----------
    Tensor m    = rms_norm(x, layer.post_attn_norm, QwenConfig::rms_eps);
    Tensor gate = silu(linear(m, layer.gate_proj));
    Tensor up   = linear(m, layer.up_proj);
    Tensor mlp  = linear(multiply(gate, up), layer.down_proj);
    x = add(x, mlp);                                    // residual
  }

  x = rms_norm(x, weights_.final_norm, QwenConfig::rms_eps);
  return linear(x, weights_.token_embeddings);          // [T, vocab] (tied embeddings)
}
