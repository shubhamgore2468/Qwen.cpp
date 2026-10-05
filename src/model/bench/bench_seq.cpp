#include "model.h"
#include "weight_loader.h"
#include "tokenizer.h"
#include "sequence.h"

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

static const char* stop_reason_name(StopReason r) {
  switch (r) {
    case StopReason::NONE: return "NONE";
    case StopReason::EOS: return "EOS";
    case StopReason::MAX_TOKENS: return "MAX_TOKENS";
    case StopReason::ABORTED: return "ABORTED";
  }
  return "?";
}

int main() {
  const int max_new_tokens = 20;
  const int EOS_TOKEN_ID = 151645;
  const std::string prompt = "Hello, how are you?";

  std::cout << "Loading weights...\n";
  Qwen3Weights weights = load_qwen_weights("weights");
  Qwen3Model model(std::move(weights));

  QwenTokenizer tokenizer("weights/vocab.txt", "weights/merges.txt");
  std::vector<int> prompt_ids = tokenizer.encode(prompt);

  Sequence seq(0, prompt_ids, max_new_tokens, EOS_TOKEN_ID);
  seq.set_status(SequenceStatus::RUNNING);

  std::cout << "step,seq_len,latency_ms\n";

  double total_ms = 0.0;
  double prefill_ms = 0.0;
  double last_token_ms = 0.0;
  int steps = 0;

  auto t0 = std::chrono::high_resolution_clock::now();
  Tensor logits = model.prefill(seq.tokens());
  auto t1 = std::chrono::high_resolution_clock::now();
  prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  std::cout << "prefill," << seq.length() << "," << prefill_ms << "\n";
  total_ms += prefill_ms;

  while (!seq.is_finished()) {
    int next = argmax_last_token(logits);

    seq.append_token(next);

    if (seq.is_finished()) {
      break;
    }

    auto d0 = std::chrono::high_resolution_clock::now();
    logits = model.decode(seq.last_token());
    auto d1 = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(d1 - d0).count();
    std::cout << steps << "," << seq.length() << "," << ms << "\n";

    total_ms += ms;
    last_token_ms = ms;
    ++steps;
  }

  double avg_decode_ms = steps > 0 ? (total_ms - prefill_ms) / steps : 0.0;
  double decode_tokens_per_sec = avg_decode_ms > 0 ? 1000.0 / avg_decode_ms : 0.0;

  std::cout << "\nfinal sequence length: " << seq.length()
            << " (prompt " << seq.prompt_length()
            << " + generated " << seq.num_generated_tokens() << ")\n";
  std::cout << "stop_reason: " << stop_reason_name(seq.stop_reason()) << "\n";

  std::cerr << "\n--- summary (Sequence + KV cache: prefill + decode) ---\n";
  std::cerr << "prefill_latency_ms:      " << prefill_ms << "\n";
  std::cerr << "last_token_latency_ms:   " << last_token_ms << "\n";
  std::cerr << "total_time_ms:           " << total_ms << "\n";
  std::cerr << "avg_decode_ms_per_token: " << avg_decode_ms << "\n";
  std::cerr << "decode_tokens_per_sec:   " << decode_tokens_per_sec << "\n";

  return 0;
}
