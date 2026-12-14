#include "block_manager.h"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

BlockManager::BlockManager(size_t num_blocks, size_t block_size)
    : block_size_(block_size) {
  if (block_size_ == 0)
    throw std::runtime_error("BlockManager: block size must be non-zero");

  blocks_.resize(num_blocks);
  // Releasing a block must never need to allocate memory.
  free_blocks_.reserve(num_blocks);
  cached_free_blocks_.reserve(num_blocks);

  for (size_t i = 0; i < num_blocks; ++i) {
    blocks_[i].id = i;

    free_blocks_.push_back(num_blocks - 1 - i);
  }
}

size_t BlockManager::allocate_block() {
  auto& available = free_blocks_.empty() ? cached_free_blocks_ : free_blocks_;
  if (available.empty()) {
    throw std::runtime_error("No free KV blocks");
  }

  const size_t id = available.back();
  KVBlock &block = blocks_[id];

  if (block.ref_count != 0) {
    throw std::runtime_error("Free list contains allocated block");
  }

  available.pop_back();

  remove_prefix(id);
  reset_block(id);

  block.ref_count = 1;

  return id;
}

void BlockManager::free_block(size_t block_id) {
  const KVBlock &block = get_block(block_id);
  if (block.ref_count > 1)
    throw std::runtime_error("BlockManager: block is still shared");
  decref(block_id);
}

void BlockManager::incref(size_t block_id) {
  KVBlock &block = get_block(block_id);
  if (block.ref_count == 0) {
    throw std::runtime_error("cannot incref a free block");
  }
  if (block.ref_count == std::numeric_limits<size_t>::max())
    throw std::runtime_error("KV block reference count overflow");

  ++block.ref_count;
}

void BlockManager::decref(size_t block_id) {

  KVBlock& block = get_block(block_id);

  if(block.ref_count == 0) {
    throw std::runtime_error("Block already free");
  }

  --block.ref_count;

  if(block.ref_count == 0){
    if (block.prefix_hash) {
      cached_free_blocks_.push_back(block_id);
    } else {
      reset_block(block_id);
      free_blocks_.push_back(block_id);
    }
  }

}

void BlockManager::reset_block(size_t block_id) {
    KVBlock& block = get_block(block_id);

    block.prefix_hash.reset();
    block.token_ids.clear();
    block.used_tokens = 0;
}

void BlockManager::remove_prefix(size_t block_id) {
  KVBlock& block = get_block(block_id);

  if(!block.prefix_hash) return;

  auto range = prefix_index_.equal_range(*block.prefix_hash);
  for (auto it = range.first; it != range.second;) {
    if (it->second == block_id)
      it = prefix_index_.erase(it);
    else
      ++it;
  }
}

void BlockManager::attach_block(
    size_t block_id, Sequence& seq
    ) {
    
    KVBlock& block = get_block(block_id);
    auto& table = seq.block_table();

    if (block.ref_count > 0 ) {
      incref(block_id);
    } else {
      
      auto it = std::find( cached_free_blocks_.begin(), cached_free_blocks_.end(), block_id);

      if (it == cached_free_blocks_.end()) throw std::runtime_error("Inactive block missing from free list");

      cached_free_blocks_.erase(it);
      block.ref_count = 1;

    }
    table.push_back(block_id);

}

void BlockManager::attach_shared_block(
    Sequence& seq, size_t block_id
) {

  KVBlock& block = get_block(block_id);
  auto& table = seq.block_table();

  if (seq.status() != SequenceStatus::WAITING ||
      seq.num_generated_tokens() != 0)
    throw std::runtime_error("Expected fresh sequence");

  if (table.size() >= (seq.prompt_length() - 1) / block_size_)
    throw std::runtime_error("Shared prefix must leave a prompt token for prefill");

  if (block.used_tokens != block_size_)
    throw std::runtime_error("Expected full block");

  if (block.ref_count == 0 &&
      (!block.prefix_hash || block.token_ids.size() != block_size_))
    throw std::runtime_error("Inactive block is not cached");

  for (size_t id : table) {
    if (id == block_id)
      throw std::runtime_error("Block already attached");

    const KVBlock& previous = get_block(id);
    if (previous.ref_count == 0 || previous.used_tokens != block_size_)
      throw std::runtime_error("Invalid existing prefix");
  }

  // Allocate table space before changing ownership.
  table.reserve(table.size() + 1);

  attach_block(block_id, seq);

}

size_t BlockManager::free_block_count() const { return free_blocks_.size() + cached_free_blocks_.size(); }

size_t BlockManager::total_block_count() const { return blocks_.size(); }

size_t BlockManager::block_size() const { return block_size_; }

KVBlock &BlockManager::get_block(size_t id) {
  if (id >= blocks_.size())
    throw std::runtime_error("invalid block id");

  return blocks_[id];
}

const KVBlock &BlockManager::get_block(size_t id) const {
  if (id >= blocks_.size())
    throw std::runtime_error("invalid block id");

  return blocks_[id];
}

size_t BlockManager::allocate_sequence(Sequence &seq, std::string_view identity) {
  const size_t needed = 1 + (seq.prompt_length() - 1) / block_size_;
  validate_prompt_prefix(seq, needed);

  auto &table = seq.block_table();
  const size_t original_blocks = table.size();
  table.reserve(needed);
  try {
    // Leave the final block private so prefill can produce next-token logits.
    if (table.empty() && !identity.empty())
      attach_cached_prefix(seq, identity, needed - 1);

    const size_t cached_tokens = table.size() * block_size_;
    allocate_prompt_suffix(seq, needed);
    seq.set_cached_tokens(cached_tokens);
    return cached_tokens;
  } catch (...) {
    // Preserve any blocks the caller attached before this allocation.
    while (table.size() > original_blocks) {
      decref(table.back());
      table.pop_back();
    }
    throw;
  }
}

void BlockManager::validate_prompt_prefix(const Sequence &seq, size_t needed) const {
  if (seq.status() != SequenceStatus::WAITING || seq.num_generated_tokens() != 0)
    throw std::runtime_error("Expected sequence before prefill");
  if (seq.block_table().size() >= needed)
    throw std::runtime_error("Shared prefix must leave a prompt token for prefill");

  for (size_t id : seq.block_table()) {
    const KVBlock &block = get_block(id);
    if (block.ref_count == 0 || block.used_tokens != block_size_)
      throw std::runtime_error("Invalid attached prefix");
  }
}

void BlockManager::attach_cached_prefix(Sequence &seq, std::string_view identity,
                                        size_t max_blocks) {
  std::optional<uint64_t> previous;
  std::unordered_set<size_t> attached_blocks;
  for (size_t logical = 0; logical < max_blocks; ++logical) {
    const auto begin = seq.tokens().begin() + logical * block_size_;
    const std::vector<int> tokens(begin, begin + block_size_);
    const uint64_t hash = compute_prefix_hash(identity, previous, tokens);
    const auto id = find_cached_block(hash, tokens);
    if (!id || !attached_blocks.insert(*id).second) break;

    attach_block(*id, seq);
    previous = hash;
  }
}

void BlockManager::allocate_prompt_suffix(Sequence &seq, size_t needed) {
  auto &table = seq.block_table();
  if (needed - table.size() > free_block_count())
    throw InsufficientBlocks();

  for (size_t logical = table.size(); logical < needed; ++logical) {
    const size_t id = allocate_block();
    table.push_back(id);
    const size_t remaining = seq.prompt_length() - logical * block_size_;
    blocks_[id].used_tokens = std::min(block_size_, remaining);
  }
}

void BlockManager::append_slot(Sequence &seq) {
  if (seq.length() == 0)
    throw std::runtime_error(
        "BlockManager: cannot append slot to empty sequence");

  const size_t position = seq.length() - 1;
  const size_t logical_block = position / block_size_;
  const size_t slot = position % block_size_;

  if (logical_block > seq.block_table().size()) {
    throw std::runtime_error("Missing earlier logical KV block");
  }

  if (logical_block == seq.block_table().size()) {
    if (slot != 0) throw std::runtime_error("Missing earlier slots in KV block");

    seq.block_table().reserve(seq.block_table().size() + 1);
    size_t block_id = allocate_block();

    seq.block_table().push_back(block_id);
  }

  const size_t phy_block = seq.block_table()[logical_block];

  KVBlock &block = get_block(phy_block);
  if (block.ref_count != 1)
    throw std::runtime_error("Expected single owner KV block");

  if (block.used_tokens != slot)
    throw std::runtime_error("KV slot already reserved or skipped");

  ++block.used_tokens;
}

void BlockManager::free_sequence(Sequence &seq) {
  for (size_t block_id : seq.block_table()) {
    decref(block_id);
  }

  seq.block_table().clear();
}

uint64_t BlockManager::compute_prefix_hash(
      std::string_view cache_identity,
      std::optional<uint64_t> previous_hash,
      const std::vector<int>& token_ids
    ){
  uint64_t hash =  14695981039346656037ULL;
  auto mix = [&](uint64_t value) {
    for(unsigned i = 0; i<8; ++i) {
      hash ^= value & 0xff;
      hash *= 1099511628211ULL;
      value >>= 8;
    }
  };

  mix(cache_identity.size());
  for(unsigned char c: cache_identity)
    mix(c);

  mix(previous_hash.has_value());
  mix(previous_hash.value_or(0));

  mix(token_ids.size());

  for(int token : token_ids) {
    if(token < 0) {
      throw std::runtime_error("Negative token ID");
    }
    mix(static_cast<uint64_t>(token));
  }
  return hash;
}


bool BlockManager::matches_prefix(
    size_t block_id,
    uint64_t expected_hash,
    const std::vector<int>& expected_tokens) const {

  const KVBlock& block = get_block(block_id);

  return block.used_tokens == block_size_ &&
         block.token_ids.size() == block_size_ &&
         expected_tokens.size() == block_size_ &&
         block.prefix_hash.has_value() &&
         *block.prefix_hash == expected_hash &&
         block.token_ids == expected_tokens;
}

void BlockManager::publish_completed(
    const Sequence& seq,
    std::string_view identity
    ) {

  std::optional<uint64_t> previous;

  const size_t full_blocks = seq.length() / block_size_;

  size_t first = full_blocks;
  while(first > 0) {
    const auto& block = get_block(seq.block_table().at(first - 1 ));

    if(block.prefix_hash){
      previous = block.prefix_hash;
      break;
    }
    --first;
  }

  for(size_t logical = first; logical < full_blocks; ++logical){
    const size_t id = seq.block_table().at(logical);

    KVBlock& block = get_block(id);

    if(block.ref_count == 0 || block.used_tokens != block_size_)
      throw std::runtime_error("Invalid completed block");
    
    const auto begin = seq.tokens().begin() + logical * block_size_;

    std::vector<int> tokens(begin, begin + block_size_);

    uint64_t hash = compute_prefix_hash( identity, previous, tokens );

    block.token_ids = std::move(tokens);
    prefix_index_.emplace(hash, id);
    block.prefix_hash = hash;
    previous = hash;

  }

}

std::optional<size_t> BlockManager::find_cached_block(
    uint64_t hash,
    const std::vector<int>& tokens
    ) const {
  
  auto range = prefix_index_.equal_range(hash);

  for(auto it = range.first; it != range.second; ++it) {
    if (matches_prefix(it->second, hash, tokens))
      return it->second;
  }
  return std::nullopt;
}

