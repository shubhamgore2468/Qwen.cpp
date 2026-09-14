#pragma once
#include "tensor.h"
#include "config.h"
#include "../../kv/kv_cache.h"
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

    Tensor forward(const std::vector<int>& token_ids);

    std::vector<KVCache> kv_cache;

    Tensor prefill(const std::vector<int>& token_ids);
    Tensor decode(int token_id);

    void clear_kv_cache();
  private:
    Qwen3Weights weights_;
};
