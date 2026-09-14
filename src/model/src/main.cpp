#include "model.h"
#include "weight_loader.h"
#include "tokenizer.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>

int argmax_last_token(const Tensor& logits) {
  size_t seq_len = logits.shape[0];
  size_t vocab = logits.shape[1];

  size_t offset = (seq_len - 1) * vocab;

  int best_id = 0;

  float best_value = logits.data[offset];

  for(size_t i = 1; i<vocab; ++i){
    float value = logits.data[offset + i];

    if(value > best_value) {
      best_value = value;
      best_id = static_cast<int>(i);
    }
  }
  return best_id;
}

std::vector<int> generate(
    Qwen3Model& model,
    std::vector<int> ids,
    int max_new_tokens
) {
    std::vector<int> tokens = ids;

    if (max_new_tokens <= 0)
        return tokens;

    // PREFILL: process entire prompt once
    Tensor logits = model.prefill(ids);

    for (int step = 0; step < max_new_tokens; ++step) {

        // Predict next token
        int next = argmax_last_token(logits);

        tokens.push_back(next);

        // No need to decode after final generated token
        if (step == max_new_tokens - 1)
            break;

        // DECODE: process ONLY the new token
        logits = model.decode(next);
    }

    return tokens;
}

float max_logit_diff(
    const Tensor& a,
    const Tensor& b
) {
    size_t vocab = a.shape[1];

    // Compare last timestep of each
    size_t a_offset = (a.shape[0] - 1) * vocab;
    size_t b_offset = (b.shape[0] - 1) * vocab;

    float max_diff = 0.0f;

    for(size_t i = 0; i < vocab; ++i) {
        float diff = std::abs(
            a.data[a_offset + i] -
            b.data[b_offset + i]
        );

        max_diff = std::max(max_diff, diff);
    }

    return max_diff;
}

void test_kv_cache(
    Qwen3Model& model,
    const std::vector<int>& prompt
) {
    std::vector<int> tokens = prompt;

    // Initial prefill
    Tensor logits = model.prefill(tokens);

    for(int step = 0; step < 5; ++step) {

        int next = argmax_last_token(logits);

        tokens.push_back(next);

        // ---- CACHED VERSION ----
        Tensor cached_logits = model.decode(next);

        // ---- FULL RECOMPUTATION ----
        // prefill clears cache and recomputes entire sequence
        Tensor full_logits = model.prefill(tokens);

        float diff = max_logit_diff(
            cached_logits,
            full_logits
        );

        int cached_next =
            argmax_last_token(cached_logits);

        int full_next =
            argmax_last_token(full_logits);

        std::cout
            << "Step " << step
            << " | token=" << next
            << " | cached_next=" << cached_next
            << " | full_next=" << full_next
            << " | max_diff=" << diff
            << "\n";

        // Cache is now rebuilt by prefill(tokens),
        // so continue normally
        logits = full_logits;
    }
}

int main() {

    std::cout << "Loading weights...\n";

    Qwen3Weights weights = load_qwen_weights("weights");
    Qwen3Model model(std::move(weights));

    QwenTokenizer tokenizer(
    "weights/vocab.txt",
    "weights/merges.txt"
    );

    std::string prompt;

    std::cout<< "Prompt :";
    std::getline(std::cin, prompt);

    std::vector<int> prompt_ids = tokenizer.encode(prompt);

    test_kv_cache(model, prompt_ids);
    std::cout<<"Generating";

    std::vector<int> output_ids = generate(model, prompt_ids, 20);

    std::vector<int> generated(output_ids.begin() + prompt_ids.size(), output_ids.end());

    std::cout << "Response:\n";
    std::cout << tokenizer.decode(generated);
    std::cout << "\n";

    return 0;
}
