#include "model_runner.h"
#include "ops.h"
#include "scheduler.h"
#include "weight_loader.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <utility>

static void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <class F>
static void rejects(F operation) {
    bool rejected = false;
    try { operation(); }
    catch (const std::runtime_error&) { rejected = true; }
    require(rejected, "Expected validation failure");
}

static float compare(const Tensor& a, const Tensor& b) {
    require(a.shape == b.shape && a.data.size() == b.data.size(), "Shape mismatch");
    float worst = 0.0f;
    for (size_t i = 0; i < a.data.size(); ++i) {
        require(std::isfinite(a.data[i]) && std::isfinite(b.data[i]), "Nonfinite output");
        worst = std::max(worst, std::abs(a.data[i] - b.data[i]));
    }
    require(worst <= 1e-5f, "Batched vs independent numerical mismatch");
    return worst;
}

static int argmax(const Tensor& logits) {
    const size_t vocab = logits.shape[1];
    const auto begin = logits.data.begin() + (logits.shape[0] - 1) * vocab;
    return static_cast<int>(std::max_element(begin, begin + vocab) - begin);
}

static std::vector<size_t> snapshot(
    const BlockManager& blocks, const std::vector<Sequence*>& seqs
) {
    std::vector<size_t> state{blocks.free_block_count()};
    for (size_t i = 0; i < blocks.total_block_count(); ++i) {
        state.push_back(blocks.get_block(i).ref_count);
        state.push_back(blocks.get_block(i).used_tokens);
    }
    for (const Sequence* seq : seqs) {
        state.push_back(seq->block_table().size());
        state.insert(state.end(), seq->block_table().begin(), seq->block_table().end());
    }
    return state;
}

static void test_rope() {
    Tensor input;
    input.shape = {3, 4, 8};
    input.data.resize(3 * 4 * 8);
    for (size_t i = 0; i < input.data.size(); ++i)
        input.data[i] = std::sin(static_cast<float>(i));
    const std::vector<size_t> positions{16, 0, 101};
    const Tensor batched = apply_rope_batch(input, QwenConfig::rope_theta, positions);
    for (size_t b = 0; b < positions.size(); ++b) {
        Tensor row, actual;
        row.shape = actual.shape = {1, 4, 8};
        row.data.assign(input.data.begin() + b * 32, input.data.begin() + (b + 1) * 32);
        actual.data.assign(batched.data.begin() + b * 32, batched.data.begin() + (b + 1) * 32);
        compare(actual, apply_rope(row, QwenConfig::rope_theta, positions[b]));
    }
    rejects([&] { apply_rope_batch(input, QwenConfig::rope_theta, {0}); });
}

static void test_scheduler() {
    BlockManager blocks(1, 4);
    Scheduler scheduler(blocks);
    Sequence oversized(0, {1, 2, 3, 4, 5}, 1, 99);
    try {
        scheduler.add_sequence(oversized);
        throw std::runtime_error("Expected oversized prompt rejection");
    } catch (const std::length_error&) {}
    require(!scheduler.has_work() && blocks.free_block_count() == 1,
            "Oversized prompt entered the queue or consumed a block");

    Sequence a(1, {1, 2, 3, 4}, 1, 99), same_id(1, {2}, 1, 99);
    scheduler.add_sequence(a);
    rejects([&] { scheduler.add_sequence(a); });
    rejects([&] { scheduler.add_sequence(same_id); });
    require(scheduler.schedule_decode().seqs.empty(), "Decode before prefill");
    require(scheduler.schedule_prefill("scheduler-test").at(0) == &a, "Exact-fit prompt was blocked");
    rejects([&] { scheduler.add_sequence(a); });
    Sequence waiting(2, {1}, 1, 99);
    scheduler.add_sequence(waiting);
    require(scheduler.schedule_prefill("scheduler-test").empty(), "Expected temporary shortage");
    a.append_token(2);
    require(scheduler.schedule_decode().seqs.empty(), "Finished request scheduled");
    require(scheduler.take_finished().at(0) == &a, "Cleanup failed");
    blocks.free_sequence(a);
    require(scheduler.schedule_prefill("scheduler-test").at(0) == &waiting,
            "Waiting prompt did not resume after a block was released");
    waiting.append_token(2);
    require(scheduler.take_finished().at(0) == &waiting && !scheduler.has_work(), "Cleanup failed");
    blocks.free_sequence(waiting);
}

static Tensor last_row(const Tensor& logits) {
    const size_t vocab = logits.shape.at(1);
    return {{logits.data.end() - vocab, logits.data.end()}, {1, vocab}};
}

static std::vector<float> shared_kv(const PagedKVCache& cache,
                                    size_t first, size_t second) {
    std::vector<float> values;
    for (size_t layer = 0; layer < cache.num_layers(); ++layer)
        for (size_t id : {first, second})
            for (size_t slot = 0; slot < cache.block(); ++slot)
                for (size_t head = 0; head < cache.num_kv_heads(); ++head)
                    for (const float* row : {cache.k_ptr(layer, id, slot, head),
                                             cache.v_ptr(layer, id, slot, head)})
                        values.insert(values.end(), row, row + cache.head_dim());
    return values;
}

static void test_shared_prefix_decode(Qwen3Model& model) {
    constexpr size_t count = 8, block_size = 4;
    const char* identity = "shared-prefix-test";
    BlockManager blocks(count, block_size), reference_blocks(count, block_size);
    PagedKVCache cache(QwenConfig::num_layers, count, block_size,
                       QwenConfig::num_kv_heads, QwenConfig::head_dim);
    PagedKVCache reference_cache(QwenConfig::num_layers, count, block_size,
                                 QwenConfig::num_kv_heads, QwenConfig::head_dim);
    ModelRunner runner(model, blocks, cache, identity);
    Scheduler scheduler(blocks);
    Sequence a(1, {1,2,3,4,5,6,7,8,9,10}, 4, -1);
    Sequence b(2, {1,2,3,4,5,6,7,8,21,22}, 4, -1);
    Sequence reference_a(3, a.tokens(), 4, -1), reference_b(4, b.tokens(), 4, -1);
    scheduler.add_sequence(a);
    scheduler.add_sequence(b);

    const auto a_logits = runner.prefill(scheduler.schedule_prefill(identity)).at(0);
    const size_t free_after_a = blocks.free_block_count();
    const auto b_logits = runner.prefill(scheduler.schedule_prefill(identity)).at(0);
    require(a.cached_tokens() == 0 && a_logits.shape.at(0) == 10, "A must compute 10 rows");
    require(b.cached_tokens() == 8 && b_logits.shape.at(0) == 2, "B must reuse 8 and compute 2 rows");
    require(blocks.free_block_count() + 1 == free_after_a, "B must allocate one private block");
    const size_t first = a.block_table().at(0), second = a.block_table().at(1);
    require(b.block_table().at(0) == first && b.block_table().at(1) == second &&
            blocks.get_block(first).ref_count == 2 && blocks.get_block(second).ref_count == 2,
            "Wrong shared blocks or reference counts");
    const auto prefix = shared_kv(cache, first, second);

    reference_blocks.allocate_sequence(reference_a);
    reference_blocks.allocate_sequence(reference_b);
    const auto expected_a = model.prefill(reference_a, reference_blocks, reference_cache);
    const auto expected_b = model.prefill(reference_b, reference_blocks, reference_cache);
    float worst = std::max(compare(last_row(a_logits), last_row(expected_a)),
                           compare(last_row(b_logits), last_row(expected_b)));

    // Leave A and B active together and feed the same tokens to their references.
    for (int step = 0; step < 3; ++step) {
        a.append_token(23 + step);
        reference_a.append_token(23 + step);
        b.append_token(26 + step);
        reference_b.append_token(26 + step);

        const size_t before = blocks.free_block_count();
        const auto logits = runner.decode(scheduler.schedule_decode());
        require(logits.size() == 2, "Expected both requests in decode batch");
        worst = std::max(worst, compare(logits[0], model.decode(reference_a, reference_blocks, reference_cache)));
        worst = std::max(worst, compare(logits[1], model.decode(reference_b, reference_blocks, reference_cache)));

        const auto current = shared_kv(cache, first, second);
        require(current.size() == prefix.size() &&
                std::memcmp(current.data(), prefix.data(), prefix.size() * sizeof(float)) == 0,
                "Decode modified shared KV");
        const bool crossed_boundary = step == 2;
        const size_t expected_slots = crossed_boundary ? 1 : 3 + step;
        require(blocks.free_block_count() + (crossed_boundary ? 2 : 0) == before &&
                a.block_table().size() == (crossed_boundary ? 4u : 3u) &&
                b.block_table().size() == a.block_table().size(),
                "Wrong allocation at decode boundary");
        require(a.block_table().back() != b.block_table().back(), "Decode tails must be private");
        for (const Sequence* seq : {&a, &b}) {
            const auto& tail = blocks.get_block(seq->block_table().back());
            require(tail.ref_count == 1 && tail.used_tokens == expected_slots, "Wrong tail ownership or occupancy");
        }
    }

    a.append_token(29);
    auto finished = scheduler.take_finished();
    require(finished.size() == 1 && finished[0] == &a, "Expected A to finish first");
    blocks.free_sequence(a);
    require(blocks.get_block(first).ref_count == 1 && blocks.get_block(second).ref_count == 1,
            "A's cleanup released B's shared blocks");
    b.append_token(30);
    finished = scheduler.take_finished();
    require(finished.size() == 1 && finished[0] == &b, "Expected B to finish");
    blocks.free_sequence(b);
    reference_blocks.free_sequence(reference_a);
    reference_blocks.free_sequence(reference_b);
    require(!scheduler.has_work() && blocks.free_block_count() == count &&
            reference_blocks.free_block_count() == count, "Shared-prefix cleanup leaked blocks");
    for (size_t id = 0; id < count; ++id)
        require(blocks.get_block(id).ref_count == 0, "Block retains an owner");
    std::cout << "PASS: shared prefix decode through block boundary, worst_max_diff=" << worst << '\n';
}

int main() {
    try {
        test_rope();
        test_scheduler();
        std::cout << "RoPE and scheduler checks passed\n" << std::flush;

        Qwen3Model model(load_qwen_weights("weights"));
        constexpr size_t count = 16, block_size = 16;
        BlockManager blocks(count, block_size), reference_blocks(count, block_size);
        PagedKVCache cache(QwenConfig::num_layers, count, block_size,
                           QwenConfig::num_kv_heads, QwenConfig::head_dim);
        PagedKVCache reference_cache(QwenConfig::num_layers, count, block_size,
                                     QwenConfig::num_kv_heads, QwenConfig::head_dim);
        ModelRunner runner(model, blocks, cache,
                           "qwen3-0.6b:weights:fp32:rope-default:v1");
        require(runner.decode(BatchDecode{}).empty(), "Empty runner batch must be a no-op");

        Sequence unallocated(9, {1}, 1, -1);
        rejects([&] { model.prefill(unallocated, blocks, cache); });

        std::vector<Sequence> sequences, references;
        sequences.reserve(3);
        references.reserve(3);
        const size_t lengths[] = {1, 15, 16};
        for (size_t i = 0; i < 3; ++i) {
            std::vector<int> prompt(lengths[i]);
            for (size_t j = 0; j < prompt.size(); ++j)
                prompt[j] = static_cast<int>(10 + i * 20 + j);
            const size_t limit = i == 1 ? 3 : 4;
            // Disable EOS for this controlled decode-parity test.
            sequences.emplace_back(i, prompt, limit, -1);
            references.emplace_back(i + 100, prompt, limit, -1);
        }
        std::vector<Tensor> prefill(3), reference_prefill(3);
        for (size_t i = 0; i < 3; ++i) {
            blocks.allocate_sequence(sequences[i]);
            prefill[i] = model.prefill(sequences[i], blocks, cache);
        }
        // Reverse allocation order to give the reference different physical blocks.
        for (size_t i = 3; i-- > 0;) {
            reference_blocks.allocate_sequence(references[i]);
            reference_prefill[i] = model.prefill(references[i], reference_blocks, reference_cache);
        }
        std::vector<Sequence*> all{&sequences[0], &sequences[1], &sequences[2]};
        for (size_t i = 0; i < 3; ++i) {
            compare(prefill[i], reference_prefill[i]);
            sequences[i].append_token(argmax(prefill[i]));
            references[i].append_token(argmax(reference_prefill[i]));
        }
        std::cout << "Prefill parity passed for lengths 1, 15, 16\n" << std::flush;

        auto rejects_unchanged = [&](const BatchDecode& batch) {
            const auto before = snapshot(blocks, all);
            rejects([&] { model.decode_batch(batch, blocks, cache); });
            require(snapshot(blocks, all) == before, "Rejected batch changed allocator state");
        };
        rejects_unchanged(BatchDecode{});
        rejects_unchanged(BatchDecode{{all[0], nullptr}});
        rejects_unchanged(BatchDecode{{all[0], all[0]}});
        // Match row zero's pending position while aliasing its writable block.
        Sequence aliased_tail(11, {sequences[0].tokens().front()}, 5, -1);
        aliased_tail.append_token(sequences[0].last_token());
        aliased_tail.block_table() = sequences[0].block_table();
        rejects_unchanged(BatchDecode{{all[0], &aliased_tail}});
        Sequence fresh(9, {1}, 5, -1);
        fresh.append_token(2);
        rejects_unchanged(BatchDecode{{all[0], &fresh}});
        sequences[2].set_status(SequenceStatus::FINISHED);
        rejects_unchanged(BatchDecode{{all[0], all[2]}});
        sequences[2].set_status(SequenceStatus::RUNNING);
        // Invalid later row must not reserve the earlier row's pending slot.
        auto& last_block = blocks.get_block(sequences[2].block_table().back());
        --last_block.used_tokens;
        rejects_unchanged(BatchDecode{{all[0], all[2]}});
        ++last_block.used_tokens;

        // Two boundary-growing requests with no free blocks: reject atomically.
        BlockManager full(2, block_size);
        PagedKVCache full_cache(QwenConfig::num_layers, 2, block_size,
                                QwenConfig::num_kv_heads, QwenConfig::head_dim);
        Sequence a(20, std::vector<int>(16, 1), 5, -1);
        Sequence b(21, std::vector<int>(16, 2), 5, -1);
        full.allocate_sequence(a);
        full.allocate_sequence(b);
        a.append_token(3);
        b.append_token(4);
        const auto before_full = snapshot(full, {&a, &b});
        rejects([&] { model.decode_batch(BatchDecode{{&a, &b}}, full, full_cache); });
        require(snapshot(full, {&a, &b}) == before_full, "Capacity failure modified blocks");
        full.free_sequence(a);
        full.free_sequence(b);
        std::cout << "Invalid-batch and capacity checks passed\n" << std::flush;

        float worst = 0.0f;
        const size_t orders[3][3] = {{2, 0, 1}, {1, 2, 0}, {0, 2, 1}};
        for (size_t step = 0; step < 3; ++step) {
            BatchDecode batch;
            std::vector<size_t> indices;
            for (size_t index : orders[step]) {
                if (!sequences[index].is_finished()) {
                    batch.seqs.push_back(&sequences[index]);
                    indices.push_back(index);
                }
            }
            const auto results = runner.decode(batch);
            require(results.size() == indices.size(), "Runner output count mismatch");
            // No new sampled token yet: these same slots cannot be reserved again.
            rejects_unchanged(batch);
            for (size_t row = 0; row < results.size(); ++row) {
                const size_t i = indices[row];
                const Tensor expected = model.decode(references[i], reference_blocks, reference_cache);
                worst = std::max(worst, compare(results[row], expected));
                require(argmax(results[row]) == argmax(expected), "Greedy token mismatch");
                sequences[i].append_token(argmax(results[row]));
                references[i].append_token(argmax(expected));
                if (sequences[i].is_finished()) {
                    blocks.free_sequence(sequences[i]);
                    reference_blocks.free_sequence(references[i]);
                }
            }
            std::cout << "step=" << step << " batch_size=" << results.size()
                      << " worst_max_diff=" << worst << "\n" << std::flush;
        }
        for (size_t i = 0; i < 3; ++i) {
            require(sequences[i].tokens() == references[i].tokens(), "Token history mismatch");
            require(sequences[i].is_finished(), "Sequence did not finish");
        }
        require(blocks.free_block_count() == count && reference_blocks.free_block_count() == count,
                "KV blocks leaked");
        std::cout << "PASS: batched decode parity, reordered/shrinking batches, block growth and cleanup\n";
        test_shared_prefix_decode(model);
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
