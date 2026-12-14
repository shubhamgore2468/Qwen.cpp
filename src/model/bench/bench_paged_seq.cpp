#include "model.h"
#include "weight_loader.h"
#include "tokenizer.h"
#include "sequence.h"
#include "block_manager.h"
#include "paged_kv_cache.h"

#include <chrono>
#include <iostream>
#include <string>

static int argmax_last_token(const Tensor& logits) {
  const size_t seq_len = logits.shape[0];
  const size_t vocab = logits.shape[1];
  const size_t offset = (seq_len - 1) * vocab;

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

static const char* stop_reason_name(StopReason reason) {
  switch (reason) {
    case StopReason::NONE: return "NONE";
    case StopReason::EOS: return "EOS";
    case StopReason::MAX_TOKENS: return "MAX_TOKENS";
    case StopReason::ABORTED: return "ABORTED";
  }
  return "UNKNOWN";
}

int main() {
  constexpr int max_new_tokens = 20;
  constexpr int eos_token_id = 151645;
  constexpr size_t num_blocks = 128;
  constexpr size_t block_size = 16;
  const std::string prompt = "Hello, how are you?";

  std::cout << "Loading weights...\n";
  Qwen3Weights weights = load_qwen_weights("weights");
  Qwen3Model model(std::move(weights));

  QwenTokenizer tokenizer("weights/vocab.txt", "weights/merges.txt");
  const std::vector<int> prompt_ids = tokenizer.encode(prompt);

  BlockManager blocks(num_blocks, block_size);
  PagedKVCache cache(
      QwenConfig::num_layers,
      num_blocks,
      block_size,
      QwenConfig::num_kv_heads,
      QwenConfig::head_dim);
  Sequence seq(0, prompt_ids, max_new_tokens, eos_token_id);

  std::cout << "prompt_tokens," << prompt_ids.size() << "\n";
  std::cout << "step,seq_len,latency_ms\n";

  const auto prefill_start = std::chrono::high_resolution_clock::now();
  blocks.allocate_sequence(seq);
  seq.set_status(SequenceStatus::RUNNING);
  Tensor logits = model.prefill(seq, blocks, cache);
  const auto prefill_end = std::chrono::high_resolution_clock::now();
  const double prefill_ms = std::chrono::duration<double, std::milli>(
      prefill_end - prefill_start).count();
  std::cout << "prefill," << seq.length() << "," << prefill_ms << "\n";

  double decode_total_ms = 0.0;
  double last_decode_ms = 0.0;
  int decode_steps = 0;

  while (!seq.is_finished()) {
    const int next = argmax_last_token(logits);
    seq.append_token(next);
    if (seq.is_finished())
      break;

    const auto decode_start = std::chrono::high_resolution_clock::now();
    logits = model.decode(seq, blocks, cache);
    const auto decode_end = std::chrono::high_resolution_clock::now();
    const double decode_ms = std::chrono::duration<double, std::milli>(
        decode_end - decode_start).count();

    std::cout << decode_steps << "," << seq.length() << "," << decode_ms << "\n";
    decode_total_ms += decode_ms;
    last_decode_ms = decode_ms;
    ++decode_steps;
  }

  const double avg_decode_ms = decode_steps > 0
      ? decode_total_ms / decode_steps
      : 0.0;
  const double total_ms = prefill_ms + decode_total_ms;

  std::cout << "\nfinal sequence length: " << seq.length()
            << " (prompt " << seq.prompt_length()
            << " + generated " << seq.num_generated_tokens() << ")\n";
  std::cout << "stop_reason: " << stop_reason_name(seq.stop_reason()) << "\n";
  std::cout << "free_blocks_after_generation: " << blocks.free_block_count() << "\n";

  std::cerr << "\n--- summary (Sequence + BlockManager + PagedKVCache) ---\n";
  std::cerr << "prefill_latency_ms:      " << prefill_ms << "\n";
  std::cerr << "last_token_latency_ms:   " << last_decode_ms << "\n";
  std::cerr << "total_time_ms:           " << total_ms << "\n";
  std::cerr << "avg_decode_ms_per_token: " << avg_decode_ms << "\n";
  std::cerr << "decode_tokens_per_sec:   "
            << (avg_decode_ms > 0.0 ? 1000.0 / avg_decode_ms : 0.0) << "\n";

  blocks.free_sequence(seq);
  return 0;
}
