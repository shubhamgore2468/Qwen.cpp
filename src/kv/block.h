#pragma once

#include <cstddef>

struct KVBlock {
  size_t id = 0;
  size_t ref_count = 0;
  size_t used_tokens = 0;
};
