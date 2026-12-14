#include "model_runner.h"
#include "scheduler.h"
#include "weight_loader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static double milliseconds(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

static int argmax_last(const Tensor& logits) {
    const size_t vocab = logits.shape[1];
    const size_t offset = (logits.shape[0] - 1) * vocab;
    int best = 0;
    for (size_t i = 0; i < vocab; ++i) {
        if (!std::isfinite(logits.data[offset + i]))
            throw std::runtime_error("Nonfinite logits");
        if (logits.data[offset + i] > logits.data[offset + best])
            best = static_cast<int>(i);
    }
    return best;
}

struct Event {
    const char* phase;
    size_t active, min_length, max_length;
    double ms;
};

struct Result {
    std::string name;
    double prefill_ms = 0, decode_ms = 0, wall_ms = 0;
    size_t decode_rounds = 0, decode_tokens = 0, generated = 0, peak_blocks = 0;
    std::vector<Event> events;
    struct PrefillStats {
        size_t request, reused_tokens, computed_rows, blocks_in_use;
    };
    std::vector<PrefillStats> prefills;
    std::vector<std::vector<int>> tokens;
};

static Result run(
    Qwen3Model& model, const std::vector<int>& prompt,
    size_t requests, bool batched, const std::string& name
) {
    constexpr size_t num_blocks = 128, block_size = 16, max_new_tokens = 20;
    constexpr int eos = -1;
    BlockManager blocks(num_blocks, block_size);
    PagedKVCache cache(QwenConfig::num_layers, num_blocks, block_size,
                       QwenConfig::num_kv_heads, QwenConfig::head_dim);
    const char* cache_identity = "qwen3-0.6b:weights:fp32:rope-default:v1";
    ModelRunner runner(model, blocks, cache, cache_identity);
    Scheduler scheduler(blocks);
    std::vector<Sequence> sequences;
    sequences.reserve(requests);
    for (size_t i = 0; i < requests; ++i) {
        sequences.emplace_back(i, prompt, max_new_tokens, eos);
        scheduler.add_sequence(sequences.back());
    }

    Result result;
    result.name = name;
    result.events.reserve(requests * (max_new_tokens + 1));
    auto release_finished = [&] {
        result.peak_blocks = std::max(result.peak_blocks, num_blocks - blocks.free_block_count());
        for (Sequence* seq : scheduler.take_finished()) blocks.free_sequence(*seq);
    };

    // No logging in the timed region. Model-call timings exclude sampling,
    // scheduling and cleanup; wall timing includes the complete engine loop.
    const auto wall_start = Clock::now();
    while (scheduler.has_work()) {
        const BatchDecode batch = scheduler.schedule_decode();
        if (!batch.seqs.empty()) {
            size_t min_length = batch.seqs.front()->length(), max_length = min_length;
            for (const Sequence* seq : batch.seqs) {
                min_length = std::min(min_length, seq->length());
                max_length = std::max(max_length, seq->length());
            }
            std::vector<Tensor> logits;
            const auto start = Clock::now();
            if (batched) {
                logits = runner.decode(batch);
            } else {
                logits.reserve(batch.seqs.size());
                for (Sequence* seq : batch.seqs)
                    logits.push_back(model.decode(*seq, blocks, cache));
            }
            const double ms = milliseconds(start, Clock::now());
            result.decode_ms += ms;
            result.decode_tokens += batch.seqs.size();
            ++result.decode_rounds;
            result.events.push_back({"decode", batch.seqs.size(), min_length, max_length, ms});
            for (size_t i = 0; i < batch.seqs.size(); ++i)
                batch.seqs[i]->append_token(argmax_last(logits[i]));
        }
        release_finished();

        const auto prefill = scheduler.schedule_prefill(name == "no_reuse3" ? "" : cache_identity);
        if (!prefill.empty()) {
            const auto start = Clock::now();
            const auto logits = runner.prefill(prefill);
            const double ms = milliseconds(start, Clock::now());
            const auto& seq = *prefill.front();
            const size_t in_use = blocks.total_block_count() - blocks.free_block_count();
            result.prefills.push_back({seq.id(), seq.cached_tokens(), logits.at(0).shape.at(0), in_use});
            result.prefill_ms += ms;
            result.events.push_back({"prefill", prefill.size(), prompt.size(), prompt.size(), ms});
            for (size_t i = 0; i < prefill.size(); ++i)
                prefill[i]->append_token(argmax_last(logits[i]));
        }
        release_finished();
    }
    result.wall_ms = milliseconds(wall_start, Clock::now());
    if (blocks.free_block_count() != num_blocks)
        throw std::runtime_error("KV blocks leaked");
    for (const Sequence& seq : sequences) {
        if (!seq.is_finished() || !seq.block_table().empty())
            throw std::runtime_error("Incomplete sequence cleanup");
        if (seq.stop_reason() != StopReason::MAX_TOKENS || seq.num_generated_tokens() != max_new_tokens)
            throw std::runtime_error("Expected 20-token benchmark workload; request ended early");
        result.generated += seq.num_generated_tokens();
        result.tokens.push_back(seq.tokens());
    }
    return result;
}

static double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

int main() {
    try {
        std::cout << std::fixed << std::setprecision(3);
        std::cout << "Loading weights; 3 repeats, no separate warmup, fresh pools per case\n" << std::flush;
        Qwen3Model model(load_qwen_weights("weights"));
        const std::vector<int> prompt(33, 42);
        std::cout << "prompt_tokens=" << prompt.size() << " max_new_tokens=20 block_size=16 num_blocks=128\n";
        const std::string names[] = {"single", "no_reuse3", "reuse3"};
        // Rotate ordering so the same case is not always first or last.
        const size_t order[3][3] = {{0, 1, 2}, {2, 0, 1}, {1, 2, 0}};
        std::vector<Result> results[3];
        std::vector<int> reference_tokens;
        for (size_t repeat = 0; repeat < 3; ++repeat) {
            for (size_t index : order[repeat]) {
                std::cout << "START repeat=" << repeat + 1 << " mode=" << names[index] << "\n" << std::flush;
                Result result = run(model, prompt, index == 0 ? 1 : 3, index != 0, names[index]);
                if (result.prefills.size() != result.tokens.size())
                    throw std::runtime_error("Expected one prefill per request");
                for (const auto& p : result.prefills) {
                    std::cout << "PREFILL repeat=" << repeat + 1 << " mode=" << result.name
                              << " request=" << p.request << " reused_tokens=" << p.reused_tokens
                              << " computed_rows=" << p.computed_rows << " blocks_in_use=" << p.blocks_in_use << '\n';
                    const size_t expected_reuse = result.name == "reuse3" && p.request > 0 ? 32 : 0;
                    if (p.reused_tokens != expected_reuse || p.computed_rows != prompt.size() - expected_reuse)
                        throw std::runtime_error("Unexpected prefill reuse or row count");
                    if (p.request == 2 && p.blocks_in_use != (result.name == "reuse3" ? 5u : 9u))
                        throw std::runtime_error("Unexpected physical block count at third admission");
                }
                if (reference_tokens.empty()) reference_tokens = result.tokens.front();
                for (const auto& tokens : result.tokens)
                    if (tokens != reference_tokens) throw std::runtime_error("Generated token parity failed");
                std::cout << "repeat,mode,event,phase,active,min_seq_len,max_seq_len,latency_ms\n";
                for (size_t i = 0; i < result.events.size(); ++i) {
                    const auto& e = result.events[i];
                    std::cout << repeat + 1 << ',' << result.name << ',' << i << ',' << e.phase << ','
                              << e.active << ',' << e.min_length << ',' << e.max_length << ',' << e.ms << '\n';
                }
                std::cout << "SUMMARY repeat=" << repeat + 1 << " mode=" << result.name
                          << " prefill_ms=" << result.prefill_ms << " decode_ms=" << result.decode_ms
                          << " model_total_ms=" << result.prefill_ms + result.decode_ms
                          << " wall_ms=" << result.wall_ms << " decode_rounds=" << result.decode_rounds
                          << " decode_tokens=" << result.decode_tokens
                          << " avg_round_ms=" << result.decode_ms / result.decode_rounds
                          << " amortized_ms_per_decode_token=" << result.decode_ms / result.decode_tokens
                          << " decode_tokens_per_sec=" << 1000.0 * result.decode_tokens / result.decode_ms
                          << " generated=" << result.generated
                          << " wall_generated_tokens_per_sec=" << 1000.0 * result.generated / result.wall_ms
                          << " peak_blocks=" << result.peak_blocks << " free_blocks_after=128\n" << std::flush;
                results[index].push_back(std::move(result));
            }
        }
        for (size_t index = 0; index < 3; ++index) {
            std::vector<double> prefill, decode, model_total, wall, tps, round, amortized;
            for (const Result& r : results[index]) {
                prefill.push_back(r.prefill_ms);
                decode.push_back(r.decode_ms);
                model_total.push_back(r.prefill_ms + r.decode_ms);
                wall.push_back(r.wall_ms);
                tps.push_back(1000.0 * r.decode_tokens / r.decode_ms);
                round.push_back(r.decode_ms / r.decode_rounds);
                amortized.push_back(r.decode_ms / r.decode_tokens);
            }
            std::cout << "MEDIAN mode=" << names[index] << " prefill_ms=" << median(prefill)
                      << " decode_ms=" << median(decode) << " model_total_ms=" << median(model_total)
                      << " wall_ms=" << median(wall) << " avg_round_ms=" << median(round)
                      << " amortized_ms_per_decode_token=" << median(amortized)
                      << " decode_tokens_per_sec=" << median(tps) << '\n';
        }
        std::cout << "PASS: identical generated tokens across all modes/repeats; all blocks released\n";
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
