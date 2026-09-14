#include "model.h"
#include "ops.h"

#include <utility>
#include <stdexcept>

Qwen3Model::Qwen3Model(Qwen3Weights weights)
  : weights_(std::move(weights)) {

    kv_cache.resize(QwenConfig::num_layers);

  }

Tensor Qwen3Model::prefill(
    const std::vector<int>& token_ids
  ) {

  clear_kv_cache();

  return forward(token_ids);
}

Tensor Qwen3Model::decode(int token_id) {
  return forward({token_id});
}

Tensor Qwen3Model::forward(
  const std::vector<int>& token_ids
) {
  Tensor x = embedding(token_ids, weights_.token_embeddings);

  if(weights_.layers.size() != QwenConfig::num_layers){
    throw std::runtime_error("model has no transformer layers");
  }

  for(size_t layer_idx = 0; layer_idx < weights_.layers.size(); ++layer_idx ){

    const auto& layer = weights_.layers[layer_idx];

    KVCache& cache = kv_cache[layer_idx];
    
    size_t start_pos = cache.seq_len();

   // ATTENTION
    Tensor norm_x = rms_norm(x, layer.input_norm, QwenConfig::rms_eps);
 
    Tensor q = linear(norm_x, layer.q_proj);
    Tensor k = linear(norm_x, layer.k_proj);
    Tensor v = linear(norm_x, layer.v_proj);

    q = reshape_heads(q, QwenConfig::num_heads, QwenConfig::head_dim);
    k = reshape_heads(k, QwenConfig::num_kv_heads, QwenConfig::head_dim);
    v = reshape_heads(v, QwenConfig::num_kv_heads, QwenConfig::head_dim);

    q = rms_norm(q, layer.q_norm, QwenConfig::rms_eps);
    k = rms_norm(k, layer.k_norm, QwenConfig::rms_eps);

    q = apply_rope(q, QwenConfig::rope_theta, start_pos);
    k = apply_rope(k, QwenConfig::rope_theta, start_pos);

    cache.append(k, v);

    Tensor attn = causal_gqa_attention(q, cache.k, cache.v);

    attn = merge_heads(attn);
    attn = linear(attn, layer.o_proj);

    x = add(x, attn);

    // MLP
    Tensor mlp_norm = rms_norm(
      x,
      layer.post_attn_norm,
      QwenConfig::rms_eps
    );

    Tensor gate = linear(mlp_norm, layer.gate_proj);
    Tensor up   = linear(mlp_norm, layer.up_proj);

    gate = silu(gate);

    Tensor mlp = multiply(gate, up);

    mlp = linear(mlp, layer.down_proj);

    x = add(x, mlp);

  }

  x = rms_norm(x, weights_.final_norm, QwenConfig::rms_eps);

  Tensor logits = linear(x, weights_.token_embeddings);


  return logits;
}

void Qwen3Model::clear_kv_cache() {
  for(auto& cache: kv_cache) {
    cache.clear();
  }
}
