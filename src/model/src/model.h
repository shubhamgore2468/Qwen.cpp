#pragma once
#include "tensor.h"
#include "config.h"
#include "../../kv/paged_kv_cache.h"
#include "../../kv/block_manager.h"
#include "../../engine/sequence.h"
#include "../../engine/batch.h"
#include <vector>

struct Qwen3LayerWeights {
  Tensor input_norm;

  Tensor q_proj;
  Tensor k_proj;
  Tensor v_proj;
  Tensor o_proj;

  Tensor q_norm;
  Tensor k_norm;

  Tensor post_attn_norm;

  Tensor gate_proj;
  Tensor up_proj;
  Tensor down_proj;
};

struct Qwen3Weights {
  Tensor token_embeddings;
  std::vector<Qwen3LayerWeights> layers;

  Tensor final_norm;
};

class Qwen3Model {
  public:
    explicit Qwen3Model(Qwen3Weights weights);

    Tensor forward(
        const std::vector<int>& token_ids,
        Sequence& seq,
        BlockManager& blocks,
        PagedKVCache& cache,
        bool is_prefill
        );

    // Reserve the prompt with allocate_sequence() before prefill.
    // For prefix reuse, set cached_tokens to the count returned by allocation.
    Tensor prefill(
        Sequence& seq,
        BlockManager& blocks,
        PagedKVCache& cache
    );
    Tensor decode(
      Sequence& seq,
      BlockManager& blocks,
      PagedKVCache& cache
    );

    Tensor decode_batch(
        const BatchDecode& batch,
        BlockManager& blocks,
        PagedKVCache& cache
    );

  private:
    Tensor forward_batch(
        const std::vector<int>& token_ids,
        const std::vector<size_t>& positions,
        const std::vector<Sequence*>& seqs,
        BlockManager& blocks,
        PagedKVCache& cache
    );

    Qwen3Weights weights_;
};
