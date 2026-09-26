#pragma once
#include "block.h"
#include "sequence.h"
#include <cstddef>
#include<vector>

class BlockManager {
  public:
    BlockManager(
        size_t num_blocks,
        size_t block_size
    );

    size_t allocate_block();

    void free_block(size_t block_id);

    void incref(size_t block_id);
    void decref(size_t block_id);

    size_t free_block_count() const;
    size_t total_block_count() const;
    size_t block_size() const;

    KVBlock& get_block(size_t block_id);
    const KVBlock& get_block(size_t block_id) const;

    void allocate_sequence(Sequence& seq);
    void append_slot(Sequence& seq);
    void free_sequence(Sequence& seq);

  private:

    size_t block_size_;

    std::vector<KVBlock> blocks_;

    std::vector<size_t> free_blocks_;
};
