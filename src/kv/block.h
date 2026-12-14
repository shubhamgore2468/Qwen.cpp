#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

struct KVBlock {
  size_t id = 0;
  size_t ref_count = 0;
  size_t used_tokens = 0; // Reserved slots; not proof that K/V computation finished.

  // Set after successful K/V computation; retained until storage is repurposed.
  std::optional<uint64_t> prefix_hash;

  std::vector<int> token_ids;
};
