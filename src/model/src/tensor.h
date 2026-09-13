#pragma once
#include <vector>
#include <cstddef>

struct Tensor {
    std::vector<float> data;
    std::vector<size_t> shape;
};
