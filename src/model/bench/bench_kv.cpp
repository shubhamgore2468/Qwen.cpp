#include "model.h"
#include "weight_loader.h"
#include "tokenizer.h"

#include <chrono>
#include <iostream>

static int argmax_last_token(const Tensor& logits) {
  size_t seq_len = logits.shape[0];
  size_t vocab = logits.shape[1];
  size_t offset = (seq_len - 1) * vocab;

  int best_id = 0;
  float best_value = logits.data[offset];

  for (size_t i = 1; i < vocab; ++i) {
    float value = logits.data[offset + i];
    if (value > best_value) {
      best_value = value;
      best_id = static_cast<int>(i);
    }
  }
  return best_id;
}

int main() {
  const int max_new_tokens = 20;
  const std::string prompt = "Hello, how are you?";

  std::cout << "Loading weights...\n";
  Qwen3Weights weights = load_qwen_weights("weights");
  Qwen3Model model(std::move(weights));

  QwenTokenizer tokenizer("weights/vocab.txt", "weights/merges.txt");
  std::vector<int> ids = tokenizer.encode(prompt);

  std::cout << "step,seq_len,latency_ms\n";

  double total_ms = 0.0;
  double first_token_ms = 0.0;
  double last_token_ms = 0.0;

  // PREFILL: process the full prompt once, builds the KV cache
  auto t0 = std::chrono::high_resolution_clock::now();
  Tensor logits = model.prefill(ids);
  auto t1 = std::chrono::high_resolution_clock::now();
  double prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  std::cout << "prefill," << ids.size() << "," << prefill_ms << "\n";
  first_token_ms = prefill_ms;
  total_ms += prefill_ms;

  for (int step = 0; step < max_new_tokens; ++step) {
    int next = argmax_last_token(logits);
    ids.push_back(next);

    auto s0 = std::chrono::high_resolution_clock::now();
    // DECODE: process only the new token, reads/appends the KV cache
    logits = model.decode(next);
    auto s1 = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(s1 - s0).count();

    std::cout << step << "," << ids.size() << "," << ms << "\n";

    total_ms += ms;
    last_token_ms = ms;
  }

  double avg_ms = total_ms / (max_new_tokens + 1);
  double tokens_per_sec = 1000.0 / (last_token_ms > 0 ? last_token_ms : avg_ms);

  std::cerr << "\n--- summary (KV cache: prefill + decode) ---\n";
  std::cerr << "prefill_latency_ms:     " << prefill_ms << "\n";
  std::cerr << "first_token_latency_ms: " << first_token_ms << "\n";
  std::cerr << "last_token_latency_ms:  " << last_token_ms << "\n";
  std::cerr << "total_time_ms:          " << total_ms << "\n";
  std::cerr << "avg_ms_per_token:       " << avg_ms << "\n";
  std::cerr << "tokens_per_sec:         " << tokens_per_sec << "\n";

  return 0;
}
