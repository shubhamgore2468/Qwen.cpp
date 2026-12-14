#include "sequence.h"

#include <stdexcept>
#include <utility>

Sequence::Sequence(
    uint64_t id,
    std::vector<int> prompt_tokens,
    size_t max_new_tokens,
    int eos_token_id
)
    : id_(id),
      tokens_(std::move(prompt_tokens)),
      prompt_length_(tokens_.size()),
      max_new_tokens_(max_new_tokens),
      status_(SequenceStatus::WAITING),
      eos_token_id_(eos_token_id)
{
    if (tokens_.empty()) {
        throw std::runtime_error(
            "Sequence cannot have an empty prompt"
        );
    }
    if (max_new_tokens_ == 0) {
        throw std::runtime_error(
            "Sequence max_new_tokens must be greater than zero"
        );
    }
}

uint64_t Sequence::id() const {
    return id_;
}

size_t Sequence::prompt_length() const {
    return prompt_length_;
}

size_t Sequence::length() const {
    return tokens_.size();
}

size_t Sequence::num_generated_tokens() const {
    return tokens_.size() - prompt_length_;
}

int Sequence::last_token() const {
    if (tokens_.empty())
        throw std::runtime_error("Sequence has no tokens");

    return tokens_.back();
}

const std::vector<int>& Sequence::tokens() const {
    return tokens_;
}

size_t Sequence::cached_tokens() const {
    return cached_tokens_;
}

void Sequence::set_cached_tokens(size_t count) {
    cached_tokens_ = count;
}

void Sequence::append_token(int token) {
    tokens_.push_back(token);

    if (token == eos_token_id_) {
      status_ = SequenceStatus::FINISHED;
      stop_reason_ = StopReason::EOS;
      return;
    }

    if (num_generated_tokens() >= max_new_tokens_) {
        status_ = SequenceStatus::FINISHED;
        stop_reason_ = StopReason::MAX_TOKENS;
    }
}

SequenceStatus Sequence::status() const {
    return status_;
}

void Sequence::set_status(SequenceStatus status) {
    status_ = status;
}

bool Sequence::is_finished() const {
    return status_ == SequenceStatus::FINISHED;
}

StopReason Sequence::stop_reason() const {
    return stop_reason_;
}

const std::vector<size_t>& Sequence::block_table() const {
    return block_table_;
}

std::vector<size_t>& Sequence::block_table() {
    return block_table_;
}
