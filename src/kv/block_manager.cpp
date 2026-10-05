#include "block_manager.h"

#include <stdexcept>

BlockManager::BlockManager(
    size_t num_blocks,
    size_t block_size
  ) : block_size_(block_size) {
  if (block_size_ == 0)
    throw std::runtime_error("BlockManager: block size must be non-zero");
  
  blocks_.resize(num_blocks);

  for(size_t i=0; i<num_blocks; ++i){
    blocks_[i].id = i;
  
    free_blocks_.push_back(num_blocks - 1 - i);
  }
}

size_t BlockManager::allocate_block() {
  if(free_blocks_.empty()) {
    throw std::runtime_error(
        "Blockmanager: no free KV blocks"
      );
  }

  size_t id = free_blocks_.back();

  free_blocks_.pop_back();

  KVBlock& block = blocks_[id];

  block.ref_count = 1;
  block.used_tokens = 0;

  return id;
}

void BlockManager::free_block(size_t block_id) {
  if(block_id >= blocks_.size()){
    throw std::runtime_error(
        "BlockManager: invalid block id"
      );
  }

  KVBlock& block = blocks_[block_id];

  if (block.ref_count > 1)
    throw std::runtime_error("BlockManager: block is still shared");
  if (block.ref_count == 0)
    throw std::runtime_error("BlockManager: block is already free");

  block.ref_count = 0;
  block.used_tokens = 0;

  free_blocks_.push_back(block_id);

}

void BlockManager::incref(size_t block_id) {
  if (block_id >= blocks_.size()){
    throw std::runtime_error("invalid block id");
  }

  ++blocks_[block_id].ref_count;
}

void BlockManager::decref(size_t block_id) {
  if (block_id >= blocks_.size()){
      throw std::runtime_error("invalid block id");
  }

  KVBlock& block = blocks_[block_id];

  if(block.ref_count == 0){
    throw std::runtime_error( "BlockManager: refcout already zero");
  }

  if (block.ref_count == 1) {
    free_block(block_id);
    return;
  }

  --block.ref_count;
}

size_t BlockManager::free_block_count() const {
  return free_blocks_.size();
}

size_t BlockManager::total_block_count() const {
  return blocks_.size();
}

size_t BlockManager::block_size() const {
    return block_size_;
}

KVBlock& BlockManager::get_block(size_t id) {
    if (id >= blocks_.size())
        throw std::runtime_error("invalid block id");

    return blocks_[id];
}

const KVBlock& BlockManager::get_block(size_t id) const {
    if (id >= blocks_.size())
        throw std::runtime_error("invalid block id");

    return blocks_[id];
}

void BlockManager::allocate_sequence(Sequence& seq) {

  if (!seq.block_table().empty())
    throw std::runtime_error("BlockManager: sequence already has blocks");

  size_t num_blocks_needed =  (seq.length() + block_size_ - 1) / block_size_;

  if (num_blocks_needed > free_blocks_.size())
    throw std::runtime_error("BlockManager: insufficient free KV blocks");

  for(size_t i=0; i<num_blocks_needed; ++i) {
    size_t block_id = allocate_block();

    seq.block_table().push_back(block_id);
  }

  //mark used used_tokens
  
  for(size_t pos = 0; pos<seq.length(); ++pos) {
    size_t logical_block = pos / block_size_;

    size_t phy_block = seq.block_table()[logical_block];

    blocks_[phy_block].used_tokens++;
  }
}

void BlockManager::append_slot(Sequence& seq) {
  if (seq.length() == 0)
    throw std::runtime_error("BlockManager: cannot append slot to empty sequence");

  size_t position = seq.length()-1;

  size_t logical_block = position / block_size_;
  size_t slot = position % block_size_;

  if(logical_block >= seq.block_table().size()) {
    size_t block_id = allocate_block();

    seq.block_table().push_back(block_id);
  }
  
  size_t phy_block = seq.block_table()[logical_block];

  blocks_[phy_block].used_tokens++;

  (void)slot;

}

void BlockManager::free_sequence(Sequence& seq) {
    for (size_t block_id : seq.block_table()) {
        decref(block_id);
    }

    seq.block_table().clear();
}
