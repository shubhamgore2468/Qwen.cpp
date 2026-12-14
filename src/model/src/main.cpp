#include "model.h"
#include "weight_loader.h"
#include "tokenizer.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <unistd.h>
#include <stdexcept>
#include <string>
#include <deque>
#include "../../engine/sequence.h"
#include "../../kv/block_manager.h"
#include "../../kv/paged_kv_cache.h"
#include "../../engine/scheduler.h"
#include "../../engine/model_runner.h"

constexpr int END_OF_TEXT = 151643;
constexpr int IM_START = 151644;
constexpr int IM_END = 151645;
constexpr int THINK_START = 151667;
constexpr int THINK_END = 151668;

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

    blocks.allocate_sequence( seq );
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
    BlockManager& blocks,
    const std::string& cache_identity,
    QwenTokenizer& tokenizer
){
    
    auto emit = [&](Sequence& seq, const Tensor&  logits){
      int next = argmax_last_token(logits);
      if (next >= END_OF_TEXT) next = IM_END;
      seq.append_token(next);

      if(next != IM_END) std::cout << tokenizer.decode({next}) << std::flush;
    };
    
    while (scheduler.has_work()) {

        auto decode_batch = scheduler.schedule_decode();

        auto decode_logits = runner.decode(decode_batch);

        for( size_t i=0; i<decode_batch.seqs.size(); ++i){
          emit(*decode_batch.seqs[i], decode_logits[i]);
        }

        for (Sequence* seq : scheduler.take_finished()) {
            blocks.free_sequence(*seq);
        }

        auto prefill_batch = scheduler.schedule_prefill(cache_identity);

        auto prefill_logits = runner.prefill(prefill_batch);

        for( size_t i=0; i<prefill_batch.size(); ++i){
          emit(*prefill_batch[i], prefill_logits[i]);
        }

        for (Sequence* seq : scheduler.take_finished()) {
            blocks.free_sequence(*seq);
        }

    }
}


std::vector<int> chat_turn(
    QwenTokenizer& tokenizer,
    const std::string& prompt
    ){
    
    std::vector<int> turn{IM_START};

    auto append = [&](const std::string& text) {
      const auto ids = tokenizer.encode(text);
      turn.insert(turn.end(), ids.begin(), ids.end());
    };

    append("user\n");
    append(prompt);
    turn.push_back(IM_END);
    append("\n");
    turn.push_back(IM_START);
    append("assistant\n");
    turn.push_back(THINK_START);
    append("\n\n");
    turn.push_back(THINK_END);
    append("\n\n");

    return turn;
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

    constexpr size_t NUM_BLOCKS = 128;
    constexpr size_t BLOCK_SIZE = 16;
    constexpr size_t MAX_NEW_TOKENS = 128;
    // The final generated token is never decoded into the KV cache.
    constexpr size_t MAX_PROMPT = NUM_BLOCKS * BLOCK_SIZE - (MAX_NEW_TOKENS - 1);

    const std::string cache_identity = "qwen3-0.6b:weights:fp32:rope-default:v1";

    BlockManager blocks(
        NUM_BLOCKS,
        BLOCK_SIZE
    );
    Scheduler scheduler(blocks);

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
        cache,
        cache_identity
    );

    const bool interactive = isatty(STDIN_FILENO);
    if (interactive)
        std::cerr << "Ready. Press Enter to send, /clear to reset, Ctrl-D to exit.\n";

    std::string prompt;
    uint64_t id = 1;

    std::deque<std::vector<int>> history;
    size_t history_size = 0;
    const auto newline = tokenizer.encode("\n");

    while (true) {
        if (interactive) std::cerr << "You> ";
        if (!std::getline(std::cin, prompt)) break;
        if (prompt.empty()) continue;
        if (prompt == "/clear") {
            history.clear();
            history_size = 0;
            if (interactive) std::cerr << "Conversation cleared.\n";
            continue;
        }

        std::vector<int> turn = chat_turn(tokenizer, prompt);
        if (turn.size() > MAX_PROMPT) {
            std::cerr << "Prompt too long. Try a shorter message.\n";
            continue;
        }
        while (history_size + turn.size() > MAX_PROMPT) {
            history_size -= history.front().size();
            history.pop_front();
        }

        std::vector<int> input;
        input.reserve(history_size + turn.size());

        for (const auto& past : history) {
            input.insert(input.end(), past.begin(), past.end());
        }
        input.insert(input.end(), turn.begin(), turn.end());

        Sequence seq(id++, std::move(input), MAX_NEW_TOKENS, IM_END);
        try {
            scheduler.add_sequence(seq);
        } catch (const std::length_error& error) {
            std::cerr << "Prompt rejected: " << error.what() << '\n';
            continue;
        }

        if (interactive) std::cout << "Qwen> " << std::flush;
        run_engine(scheduler, runner, blocks, cache_identity, tokenizer);

        std::cout << '\n';

        // Save only this exchange. The prompt already includes earlier turns.
        const auto& tokens = seq.tokens();
        turn.insert(turn.end(), tokens.begin() + seq.prompt_length(), tokens.end());
        if (turn.back() != IM_END) {
            turn.push_back(IM_END);
        }
        turn.insert(turn.end(), newline.begin(), newline.end());
        history_size += turn.size();
        history.push_back(std::move(turn));
    }
}
