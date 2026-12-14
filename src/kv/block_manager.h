#pragma once
#include "block.h"
#include "sequence.h"
#include <cstddef>
#include <stdexcept>
#include <string_view>
#include <vector>
#include <unordered_map>

struct InsufficientBlocks : std::runtime_error {
  InsufficientBlocks() : std::runtime_error("Insufficient free KV blocks") {}
};

class BlockManager {
public:
  BlockManager(size_t num_blocks, size_t block_size);

  size_t allocate_block();

  // Release an exclusively owned block. Shared owners must use decref().
  void free_block(size_t block_id);

  // Each sequence attachment (and future prefix-cache entry) owns one ref.
  // Last release returns the block to the free list; published metadata stays
  // available until the block is repurposed by allocation.
  void incref(size_t block_id);
  void decref(size_t block_id);

  // Append one full, immutable prefix block to a fresh request. The caller
  // must establish matching tokens AND preceding context, and valid K/V in
  // every layer. This manager tracks reservations, not computation readiness.
  void attach_shared_block(Sequence &seq, size_t block_id);

  size_t free_block_count() const;
  size_t total_block_count() const;
  size_t block_size() const;

  KVBlock &get_block(size_t block_id);
  const KVBlock &get_block(size_t block_id) const;

  // Attach the longest cached full prefix, then reserve remaining prompt
  // blocks. Returns reused token count; rolls back on failure.
  // An empty identity disables lookup. Allocation still honors manual attachments.
  size_t allocate_sequence(Sequence &seq, std::string_view identity = {});
  // Reserve the pending last token. Existing tail blocks must be exclusive.
  void append_slot(Sequence &seq);
  void free_sequence(Sequence &seq);

  static uint64_t compute_prefix_hash(
      std::string_view cache_identity,
      std::optional<uint64_t> previous_hash,
      const std::vector<int>& token_ids
    );

  bool matches_prefix(
      size_t block_id,
      uint64_t expected_hash,
      const std::vector<int>& expected_tokens
    ) const;

  // Call only after a successful forward has written every token in seq
  // across all layers, before appending the next sampled token.
  // Publishes full blocks only; the index does not retain an ownership ref.
  void publish_completed(
      const Sequence& seq,
      std::string_view cache_identity
      );

private:
  void validate_prompt_prefix(const Sequence &seq, size_t needed) const;
  void attach_cached_prefix(Sequence &seq, std::string_view identity,
                            size_t max_blocks);
  void allocate_prompt_suffix(Sequence &seq, size_t needed);

  void remove_prefix(size_t block_id);
  void reset_block(size_t block_id);

  size_t block_size_;

  std::vector<KVBlock> blocks_;

  std::vector<size_t> free_blocks_;
  std::vector<size_t> cached_free_blocks_;

  std::unordered_multimap<uint64_t, size_t> prefix_index_;

  std::optional<size_t> find_cached_block(
    uint64_t hash,
    const std::vector<int>& tokens) const;

  void attach_block(size_t block_id, Sequence& seq);

};
