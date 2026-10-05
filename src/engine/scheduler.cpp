#include "scheduler.h"

bool Scheduler::has_work() const {
  return !waiting_.empty() || !running_.empty();
}

void Scheduler::add_sequence(Sequence& seq) {
  seq.set_status(SequenceStatus::WAITING);
  waiting_.push_back(&seq);
}

std::vector<Sequence*> Scheduler::schedule_prefill() {
  if(waiting_.empty()){
    return {};
  }

  Sequence* seq = waiting_.front();
  waiting_.pop_front();

  seq->set_status(SequenceStatus::RUNNING);

  running_.push_back(seq);

  return {seq};
}

std::vector<Sequence*> Scheduler::schedule_decode() {
  
  std::vector<Sequence*> result;

  for(Sequence* seq: running_) {
    if(!seq -> is_finished()) {
      result.push_back(seq);
    }
  }

  return result;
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
