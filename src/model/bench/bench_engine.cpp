// Build from the project root (zsh or bash):
// c++ -O3 -std=c++17 -Wall -Wextra src/model/bench/bench_engine.cpp src/model/src/{model,ops,weight_loader}.cpp src/kv/{paged_kv_cache,block_manager}.cpp src/engine/{sequence,scheduler,model_runner}.cpp -Isrc/model/src -Isrc/kv -Isrc/engine -framework Accelerate -o bench_engine
#include "model_runner.h"
#include "scheduler.h"
#include "weight_loader.h"
#include "profiler.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

using Clock = std::chrono::steady_clock;
using Samples = std::vector<double>;
static double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Case {
    std::string name;
    std::vector<size_t> lengths;
    size_t output;
    bool shared = false;
};

struct Results {
    std::map<std::string, Samples> samples;
    std::map<std::string, std::map<std::string, ProfileStats>> operations;
    double wall = 0;
    size_t prompts = 0, reused = 0, generated = 0, decoded = 0, peak = 0;
};

// All requests arrive together. Use fixed output lengths for repeatable work.
static std::vector<std::vector<int>> run(Qwen3Model& model, const Case& c,
                                          Results& r, bool profile = false) {
    Profiler::mode = profile ? Profiler::Mode::Collect : Profiler::Mode::Off;
    constexpr size_t capacity = 128, block = 16;
    BlockManager blocks(capacity, block);
    PagedKVCache cache(QwenConfig::num_layers, capacity, block,
                       QwenConfig::num_kv_heads, QwenConfig::head_dim);
    const std::string identity = "bench-engine";
    ModelRunner runner(model, blocks, cache, identity);
    Scheduler scheduler(blocks);
    std::vector<Sequence> requests;
    for (size_t n : c.lengths) {
        std::vector<int> tokens(n, 100 + (c.shared ? 0 : requests.size()));
        tokens.back() = 200 + requests.size();
        requests.emplace_back(requests.size(), std::move(tokens), c.output, -1);
        r.prompts += n;
    }
    Samples last(requests.size()), first(requests.size());
    auto& s = r.samples;
    auto start = Clock::now();
    for (auto& seq : requests) scheduler.add_sequence(seq);
    s["enqueue_ms"].push_back(elapsed(start));

    auto process = [&](const std::vector<Sequence*>& seqs, auto invoke, bool prefill) {
        if (seqs.empty()) return;
        const char* phase = prefill ? "prefill" : "decode";
        if (prefill) {
            for (auto seq : seqs) {
                s["queue_ms"].push_back(elapsed(start));
                r.reused += seq->cached_tokens();
            }
        } else {
            s["decode_batch_size"].push_back(seqs.size());
            r.decoded += seqs.size();
        }
        if (profile) Profiler::reset();
        const auto begin = Clock::now();
        auto logits = invoke();
        const double ms = elapsed(begin);
        s[prefill ? "runner_prefill_ms" : "runner_decode_ms"].push_back(ms);
        if (profile) {
            for (const auto& [name, stat] : Profiler::stats) {
                auto& total = r.operations[phase][name];
                total.calls += stat.calls;
                total.total_ms += stat.total_ms;
            }
        }
        if (logits.size() != seqs.size()) throw std::runtime_error("Missing logits");
        for (size_t i = 0; i < seqs.size(); ++i) {
            auto& seq = *seqs[i];
            const auto& row = logits[i];
            if (row.shape.size() != 2 || row.shape[0] != 1 ||
                row.data.empty() || row.data.size() != row.shape[1])
                throw std::runtime_error("Expected one logit row per request");
            const auto sample = Clock::now();
            const auto best = std::max_element(row.data.begin(), row.data.end());
            if (!std::isfinite(*best)) throw std::runtime_error("Invalid winning logit");
            seq.append_token(static_cast<int>(best - row.data.begin()));
            const double now = elapsed(start);
            s["sample_ms"].push_back(elapsed(sample));
            const auto id = seq.id();
            if (prefill) {
                first[id] = now;
                s["ttft_ms"].push_back(now);
            } else {
                s["itl_ms"].push_back(now - last[id]);
            }
            last[id] = now;
            ++r.generated;
            if (seq.is_finished()) {
                s["time_to_last_token_ms"].push_back(now);
                if (seq.num_generated_tokens() > 1)
                    s["tpot_ms"].push_back((now - first[id]) / (seq.num_generated_tokens() - 1));
            }
        }
    };
    auto cleanup = [&] {
        r.peak = std::max(r.peak, capacity - blocks.free_block_count());
        const auto t = Clock::now();
        for (auto seq : scheduler.take_finished()) blocks.free_sequence(*seq);
        s["cleanup_ms"].push_back(elapsed(t));
    };
    while (scheduler.has_work()) {
        auto t = Clock::now();
        auto batch = scheduler.schedule_decode();
        s["schedule_decode_ms"].push_back(elapsed(t));
        process(batch.seqs, [&] { return runner.decode(batch); }, false);
        cleanup();
        t = Clock::now();
        auto prompts = scheduler.schedule_prefill(identity);
        s["schedule_prefill_ms"].push_back(elapsed(t));
        process(prompts, [&] { return runner.prefill(prompts); }, true);
        cleanup();
        if (batch.seqs.empty() && prompts.empty()) throw std::runtime_error("Scheduler stalled");
    }
    r.wall += elapsed(start);
    if (blocks.free_block_count() != capacity) throw std::runtime_error("KV block leak");
    std::vector<std::vector<int>> output;
    for (auto& seq : requests) {
        if (seq.num_generated_tokens() != c.output) throw std::runtime_error("Short output");
        output.emplace_back(seq.tokens().begin() + seq.prompt_length(), seq.tokens().end());
    }
    return output;
}

static double sum(const Samples& v) {
    return std::accumulate(v.begin(), v.end(), 0.0);
}

static void report(const Case& c, Results& r, const Results& profile) {
    auto& s = r.samples;
    std::cout << "\n=== " << c.name << " === prompt_lengths=";
    for (auto n : c.lengths) std::cout << n << ' ';
    std::cout << "output_per_request=" << c.output << " wall_ms=" << r.wall
              << " requests/s=" << 1000 * s.at("ttft_ms").size() / r.wall
              << " output_tok/s=" << 1000 * r.generated / r.wall
              << " prefill_uncached_tok/s=" << 1000 * (r.prompts-r.reused) / sum(s.at("runner_prefill_ms"))
              << " decode_tok/s=" << 1000 * r.decoded / sum(s.at("runner_decode_ms"))
              << "\npeak_active_blocks=" << r.peak << "/128 reused_prompt_tokens="
              << r.reused << "/" << r.prompts << "\nmetric,n,mean,p50,p95,p99,max\n";
    for (auto& [key, v] : s) {
        std::sort(v.begin(), v.end());
        auto q = [&values = v](double p) {
            return values[static_cast<size_t>(std::ceil(p * values.size())) - 1];
        };
        std::cout << key << ',' << v.size() << ',' << sum(v)/v.size() << ',' << q(.5)
                  << ',' << q(.95) << ',' << q(.99) << ',' << v.back() << '\n';
    }
    std::cout << "profile_pass,operation,calls,total_ms,mean_ms,pct_forward\n";
    for (const auto& [phase, ops] : profile.operations)
        for (const auto& [name, stat] : ops)
            std::cout << phase << ',' << name << ',' << stat.calls << ',' << stat.total_ms
                      << ',' << stat.total_ms/stat.calls << ','
                      << 100 * stat.total_ms/ops.at("Forward").total_ms << '\n';
    std::cout << std::flush;
}

int main(int argc, char** argv) try {
    const std::string count = argc > 1 ? argv[1] : "3";
    if (argc > 2 || count.empty() || count.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument("Usage: ./bench_engine [positive repeats]");
    const int repeats = std::stoi(count);
    if (repeats < 1) throw std::invalid_argument("Expected positive repeats");
    const auto start = Clock::now();
    Qwen3Model model(load_qwen_weights("weights"));
    std::cout << std::fixed << std::setprecision(5) << "load_ms=" << elapsed(start)
              << " repeats=" << repeats << " block_size=16 warmup=1 profile_passes=1\n";
    Results warm;
    run(model, {"warmup", {16,16}, 3}, warm);
    for (const Case& c : std::vector<Case>{
             {"single", {32}, 16}, {"long_prompt", {256}, 8},
             {"burst", {32,32,32,32}, 16}, {"mixed", {16,256,32,64}, 16},
             {"shared_prefix", {64,64,64,64}, 16, true}}) {
        Results r, profile;
        const auto expected = run(model, c, r);
        for (int i = 1; i < repeats; ++i)
            if (run(model, c, r) != expected) throw std::runtime_error("Repeat token mismatch");
        if (run(model, c, profile, true) != expected) throw std::runtime_error("Profile token mismatch");
        report(c, r, profile);
    }
} catch (const std::exception& e) {
    std::cerr << "Benchmark failed: " << e.what() << '\n';
    return 1;
}
