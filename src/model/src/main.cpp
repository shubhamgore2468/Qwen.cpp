#include "model.h"
#include "weight_loader.h"
#include "tokenizer.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include "../../engine/sequence.h"
#include "../../kv/block_manager.h"
#include "../../kv/paged_kv_cache.h"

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
    Sequence& seq,
    BlockManager& blocks,
    PagedKVCache& cache
) {

    seq.set_status(SequenceStatus::RUNNING);
    Tensor logits = model.prefill(seq, blocks, cache);


    while(!seq.is_finished()){
      int64_t next = argmax_last_token(logits);

      seq.append_token(next);

      if(seq.is_finished()) break;

      logits = model.decode(seq, blocks, cache);
    }

    blocks.free_sequence(seq);

    return seq.tokens();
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
    const std::vector<int>& prompt,
    int eos_id
) {
    constexpr size_t NUM_BLOCKS = 128;
    constexpr size_t BLOCK_SIZE = 16;

    BlockManager cached_blocks(NUM_BLOCKS, BLOCK_SIZE);

    PagedKVCache cached_cache(
        QwenConfig::num_layers,
        NUM_BLOCKS,
        BLOCK_SIZE,
        QwenConfig::num_kv_heads,
        QwenConfig::head_dim
    );

    Sequence cached_seq(
        1,
        prompt,
        10,
        eos_id
    );

    cached_seq.set_status(SequenceStatus::RUNNING);

    Tensor logits =
        model.prefill(
            cached_seq,
            cached_blocks,
            cached_cache
        );

    for (int step = 0; step < 5; ++step) {
        int next = argmax_last_token(logits);

        cached_seq.append_token(next);

        if (cached_seq.is_finished())
            break;

        // Paged cached decode
        Tensor cached_logits =
            model.decode(
                cached_seq,
                cached_blocks,
                cached_cache
            );

        // Full recomputation reference
        BlockManager full_blocks(NUM_BLOCKS, BLOCK_SIZE);

        PagedKVCache full_cache(
            QwenConfig::num_layers,
            NUM_BLOCKS,
            BLOCK_SIZE,
            QwenConfig::num_kv_heads,
            QwenConfig::head_dim
        );

        Sequence full_seq(
            2,
            cached_seq.tokens(),
            10,
            eos_id
        );

        Tensor full_logits =
            model.prefill(
                full_seq,
                full_blocks,
                full_cache
            );

        float diff =
            max_logit_diff(cached_logits, full_logits);

        std::cout
            << "Step " << step
            << " | token=" << next
            << " | max_diff=" << diff
            << "\n";

        full_blocks.free_sequence(full_seq);

        // Continue using cached path
        logits = cached_logits;
    }

    cached_blocks.free_sequence(cached_seq);
}

int main() {
    std::cout << "Loading weights...\n";

    Qwen3Weights weights =
        load_qwen_weights("weights");

    Qwen3Model model(std::move(weights));

    QwenTokenizer tokenizer(
        "weights/vocab.txt",
        "weights/merges.txt"
    );

    std::string prompt;

    std::cout << "Prompt: ";
    std::getline(std::cin, prompt);

    std::vector<int> prompt_ids =
        tokenizer.encode(prompt);

    constexpr size_t NUM_BLOCKS = 128;
    constexpr size_t BLOCK_SIZE = 16;

    const int EOS_TOKEN_ID = 151645;

    test_kv_cache(
        model,
        prompt_ids,
        EOS_TOKEN_ID
    );

    BlockManager blocks(
        NUM_BLOCKS,
        BLOCK_SIZE
    );

    PagedKVCache cache(
        QwenConfig::num_layers,
        NUM_BLOCKS,
        BLOCK_SIZE,
        QwenConfig::num_kv_heads,
        QwenConfig::head_dim
    );

    Sequence seq(
        0,
        prompt_ids,
        20,
        EOS_TOKEN_ID
    );

    auto output_ids =
        generate(
            model,
            seq,
            blocks,
            cache
        );

    std::vector<int> generated(
        output_ids.begin() + prompt_ids.size(),
        output_ids.end()
    );

    std::cout << "Response:\n";
    std::cout << tokenizer.decode(generated) << "\n";
}
