#include <vector>

#include "model.h"
#include "sequence.h"
#include "block_manager.h"
#include "paged_kv_cache"

class ModelRunner {
  public:
    ModelRunner(
        Qwwen3Model& model,
        BlockManager& blocks,
        PagedKVcache& cache
    ) : model_(model), blocks_(blocks), cache_(cache) {}

    std::vector<Tensor> prefill( const std::vector<Sequence*>& seqs);

    std::vector<Tensor> decode( const std::<Sequence*>& seqs);

  private:
    Qwen3Model& model_;
    BlockManager& blocks_;
    PagedKVCache& cache_;
}
