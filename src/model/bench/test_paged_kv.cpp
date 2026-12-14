#include "model.h"
#include "weight_loader.h"
#include "tokenizer.h"
#include "sequence.h"
#include "block_manager.h"
#include "paged_kv_cache.h"

#include <algorithm>
#include <cmath>
#include <iostream>

static int argmax_last_token(const Tensor& logits) {
  const size_t vocab = logits.shape[1];
  const size_t offset = (logits.shape[0] - 1) * vocab;
  int best_id = 0;
  float best_value = logits.data[offset];

  for (size_t i = 1; i < vocab; ++i) {
    if (logits.data[offset + i] > best_value) {
      best_value = logits.data[offset + i];
      best_id = static_cast<int>(i);
    }
  }
  return best_id;
}

static float max_last_logit_diff(const Tensor& a, const Tensor& b) {
  if (a.shape.size() != 2 || b.shape.size() != 2 ||
      a.shape[1] != b.shape[1]) {
    throw std::runtime_error("invalid logits shape");
  }

  const size_t vocab = a.shape[1];
  const size_t a_offset = (a.shape[0] - 1) * vocab;
  const size_t b_offset = (b.shape[0] - 1) * vocab;
  float max_diff = 0.0f;

  for (size_t i = 0; i < vocab; ++i) {
    max_diff = std::max(
        max_diff,
        std::abs(a.data[a_offset + i] - b.data[b_offset + i]));
  }
  return max_diff;
}

int main() {
  constexpr size_t num_blocks = 128;
  constexpr size_t block_size = 16;
  constexpr int eos_token_id = 151645;
  const std::string prompt =
      "one two three four five six seven eight nine ten eleven twelve "
      "thirteen fourteen fifteen sixteen seventeen";

  Qwen3Weights weights = load_qwen_weights("weights");
  Qwen3Model model(std::move(weights));
  QwenTokenizer tokenizer("weights/vocab.txt", "weights/merges.txt");
  const std::vector<int> prompt_ids = tokenizer.encode(prompt);

  BlockManager cached_blocks(num_blocks, block_size);
  PagedKVCache cached_cache(
      QwenConfig::num_layers,
      num_blocks,
      block_size,
      QwenConfig::num_kv_heads,
      QwenConfig::head_dim);
  Sequence cached_seq(1, prompt_ids, 10, eos_token_id);
  cached_blocks.allocate_sequence(cached_seq);
  cached_seq.set_status(SequenceStatus::RUNNING);

  Tensor logits = model.prefill(cached_seq, cached_blocks, cached_cache);
  float worst_diff = 0.0f;

  for (int step = 0; step < 5; ++step) {
    const int next = argmax_last_token(logits);
    cached_seq.append_token(next);
    if (cached_seq.is_finished())
      break;

    Tensor cached_logits =
        model.decode(cached_seq, cached_blocks, cached_cache);

    BlockManager full_blocks(num_blocks, block_size);
    PagedKVCache full_cache(
        QwenConfig::num_layers,
        num_blocks,
        block_size,
        QwenConfig::num_kv_heads,
        QwenConfig::head_dim);
    Sequence full_seq(2, cached_seq.tokens(), 10, eos_token_id);
    full_blocks.allocate_sequence(full_seq);
    Tensor full_logits = model.prefill(full_seq, full_blocks, full_cache);

    const float diff = max_last_logit_diff(cached_logits, full_logits);
    worst_diff = std::max(worst_diff, diff);
    std::cout << "step=" << step
              << " token=" << next
              << " max_diff=" << diff << "\n";

    full_blocks.free_sequence(full_seq);
    logits = cached_logits;
  }

  cached_blocks.free_sequence(cached_seq);
  std::cout << "prompt_tokens=" << prompt_ids.size()
            << " worst_max_diff=" << worst_diff << "\n";
  return worst_diff == 0.0f ? 0 : 1;
}
