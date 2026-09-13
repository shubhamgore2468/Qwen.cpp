#include "weight_loader.h"
#include "config.h"
#include <fstream>
#include <stdexcept>
#include <string>

Tensor load_tensor(
    const std::string& path,
    const std::vector<size_t>& shape
) {
    size_t count = 1;

    for (size_t d : shape)
        count *= d;

    Tensor t;
    t.shape = shape;
    t.data.resize(count);

    std::ifstream file(path, std::ios::binary);

    if (!file)
        throw std::runtime_error("Cannot open: " + path);

    file.read(
        reinterpret_cast<char*>(t.data.data()),
        count * sizeof(float)
    );

    if (!file)
        throw std::runtime_error("Failed reading: " + path);

    return t;
}

Qwen3Weights load_qwen_weights(
    const std::string& dir
) {
    Qwen3Weights weights;

    // Embedding
    weights.token_embeddings = load_tensor(
        dir + "/model_embed_tokens_weight.bin",
        {151936, 1024}
    );

    weights.layers.resize(QwenConfig::num_layers);

    for (int i = 0; i < QwenConfig::num_layers; ++i) {
        auto& layer = weights.layers[i];

        std::string prefix =
            dir + "/model_layers_" + std::to_string(i);

        layer.input_norm = load_tensor(
            prefix + "_input_layernorm_weight.bin",
            {1024}
        );

        layer.q_proj = load_tensor(
            prefix + "_self_attn_q_proj_weight.bin",
            {2048, 1024}
        );

        layer.k_proj = load_tensor(
            prefix + "_self_attn_k_proj_weight.bin",
            {1024, 1024}
        );

        layer.v_proj = load_tensor(
            prefix + "_self_attn_v_proj_weight.bin",
            {1024, 1024}
        );

        layer.q_norm = load_tensor(
            prefix + "_self_attn_q_norm_weight.bin",
            {128}
        );

        layer.k_norm = load_tensor(
            prefix + "_self_attn_k_norm_weight.bin",
            {128}
        );

        layer.o_proj = load_tensor(
            prefix + "_self_attn_o_proj_weight.bin",
            {1024, 2048}
        );

        layer.post_attn_norm = load_tensor(
            prefix + "_post_attention_layernorm_weight.bin",
            {1024}
        );

        layer.gate_proj = load_tensor(
            prefix + "_mlp_gate_proj_weight.bin",
            {3072, 1024}
        );

        layer.up_proj = load_tensor(
            prefix + "_mlp_up_proj_weight.bin",
            {3072, 1024}
        );

        layer.down_proj = load_tensor(
            prefix + "_mlp_down_proj_weight.bin",
            {1024, 3072}
        );
    }

    weights.final_norm = load_tensor(
        dir + "/model_norm_weight.bin",
        {1024}
    );

    return weights;
}
