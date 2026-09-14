#pragma once

#include "../model/src/tensor.h"

struct KVCache {
  Tensor k;
  Tensor v;

  void clear();
  size_t seq_len() const;
  void append(const Tensor& new_k, const Tensor& new_v);
};

