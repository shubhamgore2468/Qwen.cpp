#pragma once

#include "block.h"
#include "engine/sequence.h"
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <vector>

struct InsufficientBlocks : std::runtime_error {
  InsufficientBlocks() : std::runtime_error("Insufficient free KV blocks") {}
};

class BlockManager {
public:
  BlockManager(size_t num_blocks, size_t block_size);

  // Reserve the prompt and return the number of tokens prefill can skip.
  size_t allocate_sequence(Sequence& seq, std::string_view identity = {});
  void append_slot(Sequence& seq);
  void free_sequence(Sequence& seq);

  // Publish only after every layer has written its K/V for this sequence.
  void publish_completed(const Sequence& seq, std::string_view identity);

  // Manual sharing requires the caller to verify the prefix and its K/V.
  void attach_shared_block(Sequence& seq, size_t id);
  static uint64_t compute_prefix_hash(std::string_view identity,
                                      std::optional<uint64_t> previous,
                                      const std::vector<int>& tokens);
  bool matches_prefix(size_t id, uint64_t hash, const std::vector<int>& tokens) const;

  size_t allocate_block();
  void free_block(size_t id);  // Exclusive owner only.
  void incref(size_t id);
  void decref(size_t id);

  size_t free_block_count() const;
  size_t total_block_count() const;
  size_t block_size() const;
  KVBlock& get_block(size_t id);
  const KVBlock& get_block(size_t id) const;

private:
  void validate_prompt_prefix(const Sequence& seq, size_t prefix_blocks) const;
  void attach_cached_prefix(Sequence& seq, std::string_view identity, size_t limit);
  std::optional<size_t> find_cached_block(uint64_t hash, const std::vector<int>& tokens) const;
  void attach_block(size_t id, Sequence& seq);
  void reset_block(size_t id);

  size_t block_size_;
  std::vector<KVBlock> blocks_;
  std::vector<size_t> free_blocks_;
  std::vector<size_t> cached_free_blocks_;  // Unowned, but still reusable by prefix.
  std::unordered_multimap<uint64_t, size_t> prefix_index_;
};
