// config.h

#pragma once
#include <cstddef>

struct QwenConfig {
  static constexpr int vocab_size = 151936;
  static constexpr int hidden_size = 1024;
  static constexpr int intermediate_size = 3072;
  static constexpr int num_layers = 28;
  static constexpr int num_heads = 16;
  static constexpr int num_kv_heads = 8;
  static constexpr int head_dim = 128;
  static constexpr int kv_groups = (num_heads / num_kv_heads);
  static constexpr float rms_eps = 1e-6f;
  static constexpr float rope_theta = 1000000.0f;
};
