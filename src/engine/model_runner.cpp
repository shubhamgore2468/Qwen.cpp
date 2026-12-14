#include "model_runner.h"
#include <stdexcept>
#include <utility>
#include "../model/src/tensor.h"
#include "profiler.h"

namespace {
template <typename Func>
Tensor run_profiled(const char* phase, Func run) {
  if (Profiler::mode == Profiler::Mode::Off) return run();
  if (Profiler::mode == Profiler::Mode::Print) Profiler::reset();
  const auto start = ScopedTimer::Clock::now();
  Tensor logits = run();
  const auto elapsed = ScopedTimer::Clock::now() - start;
  if (Profiler::mode == Profiler::Mode::Collect) {
    Profiler::record("Forward", std::chrono::duration<double, std::milli>(elapsed).count());
    return logits;
  }

  const auto flags = std::cout.flags();
  const auto precision = std::cout.precision();
  std::cout << "\n===== " << phase << " =====\n";
  Profiler::report(std::chrono::duration<double, std::milli>(elapsed).count());
  std::cout.flags(flags);
  std::cout.precision(precision);
  return logits;
}
}  // namespace

std::vector<Tensor> ModelRunner::decode(const BatchDecode& batch) {
  if (batch.seqs.empty())
    return {};

  const Tensor logits = run_profiled("DECODE", [&] {
    return model_.decode_batch(batch, blocks_, cache_);
  });

  if (logits.shape.size() != 2 || logits.shape[0] != batch.seqs.size())
    throw std::runtime_error("Batched decode output shape mismatch");

  for (Sequence* seq : batch.seqs)
    blocks_.publish_completed(*seq, cache_identity_);
  
  const size_t vocab = logits.shape[1];
  
  std::vector<Tensor> outputs;
  
  outputs.reserve(batch.seqs.size());

  for (size_t b = 0; b < batch.seqs.size(); ++b) {
    Tensor row;
    row.shape = {1, vocab};
    row.data.assign(logits.data.begin() + b * vocab,
                    logits.data.begin() + (b + 1) * vocab);
    outputs.push_back(std::move(row));
  }

  return outputs;
}

std::vector<Tensor> ModelRunner::prefill(
    const std::vector<Sequence*>& seqs
) {
    std::vector<Tensor> outputs;
    outputs.reserve(seqs.size());

    for (Sequence* seq : seqs) {
        Tensor logits = run_profiled("PREFILL", [&] {
            return model_.prefill(*seq, blocks_, cache_);
        });
        blocks_.publish_completed(*seq, cache_identity_);

        outputs.push_back(std::move(logits));
    }

    return outputs;
}
