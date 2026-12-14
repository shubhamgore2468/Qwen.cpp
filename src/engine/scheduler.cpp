#include "scheduler.h"
#include "sequence.h"
#include <stdexcept>

bool Scheduler::has_work() const {
  return !waiting_.empty() || !running_.empty();
}

void Scheduler::add_sequence(Sequence& seq) {
  for (const auto* queue : {&waiting_, &running_}) {
    for (const Sequence* existing : *queue) {
      if (existing == &seq || existing->id() == seq.id())
        throw std::runtime_error("Sequence already registered with scheduler");
    }
  }
  if (seq.status() != SequenceStatus::WAITING ||
      !seq.block_table().empty() || seq.num_generated_tokens() != 0)
    throw std::runtime_error("Scheduler requires a fresh sequence");
  const size_t required_blocks = 1 + (seq.prompt_length() - 1) / blocks_.block_size();
  if (required_blocks > blocks_.total_block_count())
    throw std::length_error("Prompt exceeds total KV cache capacity");
  seq.set_status(SequenceStatus::WAITING);
  waiting_.push_back(&seq);
}

std::vector<Sequence*> Scheduler::schedule_prefill(
    std::string_view cache_identity
) {
    if (waiting_.empty()) {
        return {};
    }

    Sequence* seq = waiting_.front();

    try {

      blocks_.allocate_sequence(*seq, cache_identity);
        
    } catch (const InsufficientBlocks&) {
        return {};
    }

    waiting_.pop_front();

    seq->set_status(SequenceStatus::RUNNING);

    running_.push_back(seq);

    return {seq};
}

BatchDecode Scheduler::schedule_decode() {
    BatchDecode batch;

    for (Sequence* seq : running_) {

        if (seq->is_finished())
            continue;

        batch.seqs.push_back(seq);

    }

    return batch;
}

std::vector<Sequence*> Scheduler::take_finished() {
  std::vector<Sequence*> finished;

  auto it = running_.begin();

  while (it != running_.end()){

    Sequence*seq = *it;

    if(seq->is_finished()) {
      finished.push_back(seq);
      it = running_.erase(it);
    } else {
      ++it;
    }
  }
  return finished;
}
