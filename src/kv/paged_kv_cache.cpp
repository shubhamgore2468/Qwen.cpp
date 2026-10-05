#include "paged_kv_cache.h"
#include <algorithm>
#include <stdexcept>

PagedKVCache::PagedKVCache(
    size_t num_layers,
    size_t num_blocks,
    size_t block_size,
    size_t num_kv_heads,
    size_t head_dim
  ):
   num_layers_(num_layers),
   num_blocks_(num_blocks),
   block_size_(block_size),
   num_kv_heads_(num_kv_heads),
   head_dim_(head_dim)

  {
    layers_.resize(num_layers_);

    size_t elements_per_layer = num_blocks_ * block_size_ * num_kv_heads_ * head_dim_;

    for(auto& layer : layers_) {
      layer.k.resize(elements_per_layer, 0.0f);
      layer.v.resize(elements_per_layer, 0.0f);
    }
  }

size_t PagedKVCache::offset(
    size_t block_id, size_t slot, size_t head,size_t dim
    ) const {
  return (((block_id * block_size_ + slot) * num_kv_heads_ + head) * head_dim_ + dim);
}

void PagedKVCache::write_token(
    size_t layer,
    size_t block_id,
    size_t slot,
    const Tensor& k,
    const Tensor& v,
    size_t token_index
  ) {

    if(layer>=num_layers_)
      throw std::runtime_error("invalid layer");

    if(block_id >= num_blocks_)
      throw std::runtime_error("invalid block");
    if (slot >= block_size_)
      throw std::runtime_error("invalid_slot");
    if (k.shape != v.shape || k.shape.size() != 3)
      throw std::runtime_error("invalid KV shape");

    if (k.shape[1] != num_kv_heads_ || k.shape[2] != head_dim_)
      throw std::runtime_error("wrong KV dim");

    if (token_index >= k.shape[0])
      throw std::runtime_error("invalid token index");
    
    for(size_t h=0; h<num_kv_heads_; ++h) {
      for(size_t d = 0; d<head_dim_; ++d) {

        size_t src = (token_index * num_kv_heads_ + h) * head_dim_ + d;

        size_t dst = offset(block_id, slot, h, d);

        layers_[layer].k[dst] = k.data[src];
        layers_[layer].v[dst] = v.data[src];

      }
    }
}

const float* PagedKVCache::k_ptr(
        size_t layer_idx,
        size_t phy_block,
        size_t slot,
        size_t kv_head
    ) const {

    if (layer_idx >= num_layers_)
        throw std::runtime_error("invalid layer");

    if (phy_block >= num_blocks_)
        throw std::runtime_error("invalid block");

    if (slot >= block_size_)
        throw std::runtime_error("invalid slot");

    if (kv_head >= num_kv_heads_)
        throw std::runtime_error("invalid KV head");
    
    size_t start = offset(phy_block, slot, kv_head, 0);

    return layers_[layer_idx].k.data() + start;
}

const float* PagedKVCache::v_ptr(
        size_t layer_idx,
        size_t phy_block,
        size_t slot,
        size_t kv_head
    ) const {

    if (layer_idx >= num_layers_)
        throw std::runtime_error("invalid layer");

    if (phy_block >= num_blocks_)
        throw std::runtime_error("invalid block");

    if (slot >= block_size_)
        throw std::runtime_error("invalid slot");

    if (kv_head >= num_kv_heads_)
        throw std::runtime_error("invalid KV head");
    
    size_t start = offset(phy_block, slot, kv_head, 0);

    return layers_[layer_idx].v.data() + start;
}

Tensor PagedKVCache::gather_keys(size_t layer, const Sequence& seq) const {
    if (layer >= num_layers_)
        throw std::runtime_error("invalid layer");
    Tensor out;
    out.shape = {seq.length(), num_kv_heads_, head_dim_};
    out.data.resize(seq.length() * num_kv_heads_ * head_dim_);
    const auto& table = seq.block_table();
    for (size_t pos = 0; pos < seq.length(); ++pos) {
        const float* src = k_ptr(layer, table[pos / block_size_],
                                 pos % block_size_, 0);
        std::copy(src, src + num_kv_heads_ * head_dim_,
                  out.data.data() + pos * num_kv_heads_ * head_dim_);
    }
    return out;
}

Tensor PagedKVCache::gather_values(size_t layer, const Sequence& seq) const {
    if (layer >= num_layers_)
        throw std::runtime_error("invalid layer");
    Tensor out;
    out.shape = {seq.length(), num_kv_heads_, head_dim_};
    out.data.resize(seq.length() * num_kv_heads_ * head_dim_);
    const auto& table = seq.block_table();
    for (size_t pos = 0; pos < seq.length(); ++pos) {
        const float* src = v_ptr(layer, table[pos / block_size_],
                                 pos % block_size_, 0);
        std::copy(src, src + num_kv_heads_ * head_dim_,
                  out.data.data() + pos * num_kv_heads_ * head_dim_);
    }
    return out;
}
