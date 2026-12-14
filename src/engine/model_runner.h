#pragma once

#include <vector>
#include <string>
#include <utility>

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
        PagedKVCache& cache,
        std::string cache_identity
    ) : model_(model), blocks_(blocks), cache_(cache),
        cache_identity_(std::move(cache_identity)) {}

    std::vector<Tensor> prefill( const std::vector<Sequence*>& seqs);

    std::vector<Tensor> decode( const BatchDecode& batch );

  private:
    Qwen3Model& model_;
    BlockManager& blocks_;
    PagedKVCache& cache_;
    // Identifies the weights/configuration bound to this cache pool.
    const std::string cache_identity_;
};
