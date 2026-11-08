#pragma once

#include <vector>

#include "model.h"
#include "sequence.h"
#include "block_manager.h"
#include "../kv/paged_kv_cache.h"
#include "batch.h"

class ModelRunner {
  public:
    ModelRunner(
        Qwen3Model& model,
        BlockManager& blocks,
        PagedKVCache& cache
    ) : model_(model), blocks_(blocks), cache_(cache) {}

    std::vector<Tensor> prefill( const std::vector<Sequence*>& seqs);

    std::vector<Tensor> decode( const BatchDecode& batch );

  private:
    Qwen3Model& model_;
    BlockManager& blocks_;
    PagedKVCache& cache_;
};
