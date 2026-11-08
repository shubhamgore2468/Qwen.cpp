#include "config.h"
#include "ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr size_t block_size = 16;
constexpr size_t num_blocks = 11;
constexpr size_t num_layers = 3;
constexpr size_t q_heads = QwenConfig::num_heads;
constexpr size_t kv_heads = QwenConfig::num_kv_heads;
constexpr size_t head_dim = QwenConfig::head_dim;
constexpr float tolerance = 1e-5f;

Tensor random_tensor(size_t tokens, size_t heads, std::mt19937& rng, float scale) {
    Tensor tensor;
    tensor.shape = {tokens, heads, head_dim};
    tensor.data.resize(tokens * heads * head_dim);
    for (float& value : tensor.data) {
        // Fixed seed and explicit conversion keep the fixture reproducible.
        value = (static_cast<float>(rng() % 20001) / 10000.0f - 1.0f) * scale;
    }
    return tensor;
}

Tensor rows(const Tensor& tensor, size_t start, size_t count) {
    const size_t row_size = tensor.shape[1] * tensor.shape[2];
    Tensor result;
    result.shape = {count, tensor.shape[1], tensor.shape[2]};
    result.data.assign(tensor.data.begin() + start * row_size,
                       tensor.data.begin() + (start + count) * row_size);
    return result;
}

float check_close(const Tensor& actual, const Tensor& expected,
                  float allowed, const std::string& context) {
    if (actual.shape != expected.shape || actual.data.size() != expected.data.size())
        throw std::runtime_error(context + ": shape mismatch");
    float max_diff = 0.0f;
    for (size_t i = 0; i < actual.data.size(); ++i) {
        // Reject NaNs explicitly: std::max alone can hide NaN differences.
        if (!std::isfinite(actual.data[i]) || !std::isfinite(expected.data[i]))
            throw std::runtime_error(context + ": nonfinite output at " + std::to_string(i));
        const float diff = std::abs(actual.data[i] - expected.data[i]);
        max_diff = std::max(max_diff, diff);
        if (diff > allowed)
            throw std::runtime_error(context + ": mismatch at " + std::to_string(i) +
                                     ", abs_diff=" + std::to_string(diff));
    }
    return max_diff;
}

struct LayerInputs {
    Tensor q, k, v;
};

float test_case(size_t tokens, bool fragmented, bool large_scores, size_t& comparisons) {
    // Token IDs are placeholders; this is a layer-operator test with no weights.
    Sequence seq(1, std::vector<int>(tokens, 1), 1, -1);
    const std::vector<size_t> mapping = fragmented
        ? std::vector<size_t>{7, 2, 9}
        : std::vector<size_t>{0, 1, 2};
    const size_t needed = (tokens + block_size - 1) / block_size;
    seq.block_table().assign(mapping.begin(), mapping.begin() + needed);
    PagedKVCache cache(num_layers, num_blocks, block_size, kv_heads, head_dim);

    // Poison all storage before writing the valid prefix. Reading an unused
    // physical block or an unwritten slot in the partial tail must fail.
    Tensor poison;
    poison.shape = {block_size, kv_heads, head_dim};
    poison.data.assign(block_size * kv_heads * head_dim,
                       std::numeric_limits<float>::quiet_NaN());
    for (size_t layer = 0; layer < num_layers; ++layer)
        for (size_t block = 0; block < num_blocks; ++block)
            for (size_t slot = 0; slot < block_size; ++slot)
                cache.write_token(layer, block, slot, poison, poison, slot);

    std::mt19937 rng(static_cast<uint32_t>(1701 + tokens + (large_scores ? 100 : 0)));
    std::vector<LayerInputs> inputs;
    for (size_t layer = 0; layer < num_layers; ++layer) {
        // Independent Q/K/V and layer values expose head and layer mix-ups.
        const float scale = large_scores ? 30.0f : 1.0f;
        inputs.push_back({random_tensor(tokens, q_heads, rng, scale),
                          random_tensor(tokens, kv_heads, rng, scale),
                          random_tensor(tokens, kv_heads, rng, 2.0f)});
        for (size_t pos = 0; pos < tokens; ++pos)
            cache.write_token(layer, seq.block_table()[pos / block_size],
                              pos % block_size, inputs.back().k, inputs.back().v, pos);
    }

    // Compare after every layer is populated so incorrect layer selection
    // cannot be hidden by checking a layer immediately after its write.
    float worst = 0.0f;
    for (size_t layer = 0; layer < num_layers; ++layer) {
        const std::string context = "tokens=" + std::to_string(tokens) +
            " mapping=" + (fragmented ? "fragmented" : "contiguous") +
            " scores=" + (large_scores ? "large" : "normal") +
            " layer=" + std::to_string(layer);
        const Tensor gathered_k = cache.gather_keys(layer, seq);
        const Tensor gathered_v = cache.gather_values(layer, seq);
        check_close(gathered_k, inputs[layer].k, 0.0f, context + " gathered K");
        check_close(gathered_v, inputs[layer].v, 0.0f, context + " gathered V");

        const char* modes[] = {"prefill", "decode", "suffix"};
        const size_t lengths[] = {tokens, 1, std::min(size_t{3}, tokens)};
        for (size_t mode = 0; mode < 3; ++mode) {
            const size_t query_len = lengths[mode];
            const size_t start_pos = tokens - query_len;
            const Tensor q = rows(inputs[layer].q, start_pos, query_len);

            // Same query, same sequence, same layer's K/V. The reference
            // reconstructs contiguous K/V and uses the original causal GQA.
            // Its implicit prefix length is kv_len - q_len == start_pos.
            const Tensor reference = causal_gqa_attention(q, gathered_k, gathered_v);
            const Tensor paged = paged_gqa_attn(q, cache, seq, layer, start_pos);
            worst = std::max(worst, check_close(paged, reference, tolerance,
                                                context + " " + modes[mode]));
            ++comparisons;
        }
    }
    return worst;
}
} // namespace

int main() {
    try {
        size_t comparisons = 0;
        float worst = 0.0f;
        std::cout << std::scientific << std::setprecision(6);
        for (size_t tokens : {1, 15, 16, 17, 31, 32, 33}) {
            for (bool fragmented : {false, true}) {
                for (bool large_scores : {false, true}) {
                    const float diff = test_case(tokens, fragmented, large_scores, comparisons);
                    worst = std::max(worst, diff);
                    std::cout << "tokens=" << tokens
                              << " mapping=" << (fragmented ? "fragmented" : "contiguous")
                              << " scores=" << (large_scores ? "large" : "normal")
                              << " max_diff=" << diff << '\n';
                }
            }
        }
        std::cout << "PASS: " << comparisons << " direct paged-vs-gather attention comparisons"
                  << ", worst_max_diff=" << worst << ", tolerance=" << tolerance << '\n';
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
