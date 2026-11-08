#include "model_runner.h"
#include <stdexcept>
#include <utility>

std::vector<Tensor> ModelRunner::decode(const BatchDecode& batch) {
  if (batch.seqs.empty())
    return {};

  const Tensor logits = model_.decode_batch(batch, blocks_, cache_);
  if (logits.shape.size() != 2 || logits.shape[0] != batch.seqs.size())
    throw std::runtime_error("Batched decode output shape mismatch");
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

std::vector<Tensor> ModelRunner::prefill ( const std::vector<Sequence*>& seqs){
  std::vector<Tensor> outputs;
  outputs.reserve(seqs.size());

  for(Sequence* seq: seqs) {
    outputs.push_back(
      model_.prefill(*seq, blocks_, cache_)
    );
  }

  return outputs;
}
