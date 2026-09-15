#include "block_manager.h"

#include <stdexcept>

BlockManager::BlockManager(
    size_t num_blocks,
    size_t block_size
  ) : block_size_(block_size) {
  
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

  --block.ref_count;

  if(block.ref_count == 0){
    free_block(block_id);
  }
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
