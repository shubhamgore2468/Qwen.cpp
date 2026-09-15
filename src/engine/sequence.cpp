#include "sequence.h"

#include <stdexcept>
#include <utility>

Sequence::Sequence(
    uint64_t id,
    std::vector<int> prompt_tokens,
    size_t max_new_tokens
)
    : id_(id),
      tokens_(std::move(prompt_tokens)),
      prompt_length_(tokens_.size()),
      max_new_tokens_(max_new_tokens),
      status_(SequenceStatus::WAITING)
{
    if (tokens_.empty()) {
        throw std::runtime_error(
            "Sequence cannot have an empty prompt"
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

void Sequence::append_token(int token) {
    tokens_.push_back(token);

    if (num_generated_tokens() >= max_new_tokens_) {
        status_ = SequenceStatus::FINISHED;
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

const std::vector<size_t>& Sequence::block_table() const {
    return block_table_;
}

std::vector<size_t>& Sequence::block_table() {
    return block_table_;
}
