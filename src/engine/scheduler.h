#pragma once

#include <deque>
#include <vector>
#include "sequence.h"
#include "batch.h"

class Scheduler {
public:
    void add_sequence(Sequence& seq);

    std::vector<Sequence*> schedule_prefill();

    BatchDecode schedule_decode();

    std::vector<Sequence*> take_finished();

    bool has_work() const;

private:
    std::deque<Sequence*> waiting_;
    std::deque<Sequence*> running_;
};
