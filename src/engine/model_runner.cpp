#include "model_runner.h"

std::vector<Tensor> ModelRunner::decode ( const std::vector<Sequence*>& seqs){
  std::vector<Tensor> outputs;
  outputs.reserve(seqs.size());

  for(Sequence* seq: seqs) {
    outputs.push_back(
      model.decode(*seq, blocks_, cache_)
    );
  }

  return outputs;
}

std::vector<Tensor> ModelRunner::prefill ( const std::vector<Sequence*>& seqs){
  std::vector<Tensor> outputs;
  outputs.reserve(seqs.size());

  for(Sequence* seq: seqs) {
    outputs.push_back(
      model.prefill(*seq, blocks_, cache_)
    );
  }

  return outputs;
}
