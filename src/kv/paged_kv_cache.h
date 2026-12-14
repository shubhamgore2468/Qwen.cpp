#pragma once

#include "tensor.h"
#include "sequence.h"

#include <cstddef>
#include <vector>

struct LayerKVPool {
  std::vector<float> k;
  std::vector<float> v;
};

class PagedKVCache {
  public:
    PagedKVCache(
        size_t num_layers,
        size_t num_blocks,
        size_t block_size,
        size_t num_kv_heads,
        size_t head_dim
    );

    void write_token(
        size_t layer,
        size_t block_id,
        size_t slot,
        const Tensor& k,
        const Tensor& v,
        size_t token_index
    );

    const float* k_ptr(
        size_t layer_idx,
        size_t phy_block,
        size_t slot,
        size_t kv_head
    ) const;

    const float* v_ptr(
        size_t layer_idx,
        size_t phy_block,
        size_t slot,
        size_t kv_head
    ) const;

    size_t num_kv_heads() const { return num_kv_heads_; }
    size_t head_dim() const { return head_dim_; }
    size_t block() const { return block_size_; }
    size_t num_layers() const { return num_layers_; }
    size_t num_blocks() const { return num_blocks_; }

  private:
    size_t num_layers_;
    size_t num_blocks_;
    size_t block_size_;
    size_t num_kv_heads_;
    size_t head_dim_;

    std::vector<LayerKVPool> layers_;

    size_t offset(
        size_t block_id,
        size_t slot,
        size_t head,
        size_t dim
      ) const;

  public:
    Tensor gather_keys(
        size_t layer,
        const Sequence& seq
      ) const;

    Tensor gather_values(
        size_t layer,
        const Sequence& seq
      ) const;

};
