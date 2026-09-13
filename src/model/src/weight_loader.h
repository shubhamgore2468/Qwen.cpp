#pragma once

#include "tensor.h"
#include "model.h"
#include <string>
#include <vector>

Tensor load_tensor(
    const std::string& path,
    const std::vector<size_t>& shape
);

Qwen3Weights load_qwen_weights(
    const std::string& weights_dir
);
