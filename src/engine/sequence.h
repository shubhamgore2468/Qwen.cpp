#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

enum class SequenceStatus {
  WAITING,
  RUNNING,
  FINISHED
};

enum class StopReason {
  NONE,
  EOS,
  MAX_TOKENS,
  ABORTED
};

class Sequence {
  public:
    Sequence(
        uint64_t id,
        std::vector<int> prompt_tokens,
        size_t max_new_tokens,
        int eos_token_id
    );

    uint64_t id() const;

    size_t prompt_length() const;
    size_t length() const;
    size_t num_generated_tokens() const;

    int last_token() const;

    const std::vector<int>& tokens() const;

    void append_token(int token);

    SequenceStatus status() const;

    void set_status(SequenceStatus status);

    bool is_finished() const;

    StopReason stop_reason() const;

    const std::vector<size_t>& block_table() const;

    std::vector<size_t>& block_table();

    size_t cached_tokens() const;

    void set_cached_tokens(size_t count);

  private:
    uint64_t id_;
    std::vector<int> tokens_;
    size_t prompt_length_;
    size_t max_new_tokens_;

    SequenceStatus status_;

    std::vector<size_t> block_table_;

    int eos_token_id_;
    StopReason stop_reason_ = StopReason::NONE;

    size_t cached_tokens_ = 0;
};

