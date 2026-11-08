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
#include "../../engine/scheduler.h"
#include "../../engine/model_runner.h"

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

void run_engine(
    Scheduler& scheduler,
    ModelRunner& runner,
    BlockManager& blocks
   ) {

    while (scheduler.has_work()) {

        auto decode_batch = scheduler.schedule_decode();

        auto decode_logits = runner.decode(decode_batch);

        for( size_t i=0; i<decode_batch.seqs.size(); ++i){
          int next = argmax_last_token(decode_logits[i]);

          decode_batch.seqs[i]->append_token(next);
        }

        for (Sequence* seq : scheduler.take_finished()) {
            blocks.free_sequence(*seq);
        }

        auto prefill_batch = scheduler.schedule_prefill();

        auto prefill_logits = runner.prefill(prefill_batch);

        for( size_t i=0; i<prefill_batch.size(); ++i){
          int next = argmax_last_token(prefill_logits[i]);
          prefill_batch[i]->append_token(next);
        }

        for (Sequence* seq : scheduler.take_finished()) {
            blocks.free_sequence(*seq);
        }

    }
}

int main() {

    Scheduler scheduler;
    std::cout << "Loading weights...\n";

    Qwen3Weights weights =
        load_qwen_weights("weights");

    Qwen3Model model(std::move(weights));

    QwenTokenizer tokenizer(
        "weights/vocab.txt",
        "weights/merges.txt"
    );

    std::vector<int> prompt1 = tokenizer.encode("Hello");

    std::vector<int> prompt2 = tokenizer.encode("What is CUDA?");

    std::vector<int> prompt3 = tokenizer.encode("Explain transformers");

    constexpr size_t NUM_BLOCKS = 128;
    constexpr size_t BLOCK_SIZE = 16;

    const int EOS_TOKEN_ID = 151645;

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

    ModelRunner runner(
        model,
        blocks,
        cache
    );

   Sequence seq1(1,prompt1,20,EOS_TOKEN_ID);

   Sequence seq2(2,prompt2,20,EOS_TOKEN_ID);

   Sequence seq3(3,prompt3,20,EOS_TOKEN_ID);

   scheduler.add_sequence(seq1);
   scheduler.add_sequence(seq2);
   scheduler.add_sequence(seq3);

   run_engine(
       scheduler,
       runner,
       blocks
    ); 

    for(const Sequence* seq: {&seq1, &seq2, &seq3}) {
      const auto &tokens = seq->tokens();
      std::vector<int> generated(tokens.begin() + seq->prompt_length(), tokens.end());

      std::cout << "Sequence " <<seq->id() << ": " <<tokenizer.decode(generated) << "\n";
    }   
}
