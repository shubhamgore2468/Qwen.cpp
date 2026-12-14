#pragma once

#include <deque>
#include <vector>
#include "sequence.h"
#include "batch.h"
#include "block_manager.h"
#include <string_view>

class Scheduler {
public:
    explicit Scheduler(BlockManager& blocks) : blocks_(blocks) {}

    void add_sequence(Sequence& seq);

    std::vector<Sequence*> schedule_prefill(
        std::string_view cache_identity
    );

    BatchDecode schedule_decode();

    std::vector<Sequence*> take_finished();

    bool has_work() const;

private:
    BlockManager& blocks_;
    std::deque<Sequence*> waiting_;
    std::deque<Sequence*> running_;
};
