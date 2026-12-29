#include "kv/block_manager.h"

#include <iostream>
#include <stdexcept>
#include <vector>

static void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

template <class F> static void rejects(F operation) {
  try {
    operation();
  } catch (const std::runtime_error &) {
    return;
  }
  throw std::runtime_error("Expected rejection");
}

static void test_lifetime() {
  BlockManager blocks(2, 4);
  const size_t id = blocks.allocate_block();
  blocks.incref(id); // A second owner, such as a future prefix-cache entry.
  rejects([&] { blocks.free_block(id); });
  blocks.decref(id);
  require(blocks.get_block(id).ref_count == 1,
          "Released another owner's block");
  blocks.free_block(id);
  require(blocks.free_block_count() == 2, "Last release did not reclaim block");
  rejects([&] { blocks.decref(id); });
  rejects([&] { blocks.free_block(id); });
  rejects([&] { blocks.incref(id); });
  rejects([&] { blocks.decref(2); });
}

static void test_shared_prefix() {
  BlockManager blocks(4, 4);
  Sequence source(1, {1, 2, 3, 4}, 4, -1);
  Sequence target(2, {1, 2, 3, 4, 5}, 4, -1);
  blocks.allocate_sequence(source);
  const size_t shared = source.block_table()[0];
  // Metadata-only fixture: real callers must compute K/V before sharing.
  blocks.attach_shared_block(target, shared);
  require(blocks.get_block(shared).ref_count == 2, "Attachment lost an owner");
  require(blocks.free_block_count() == 3, "Sharing allocated another block");
  rejects([&] { blocks.attach_shared_block(target, shared); });
  require(blocks.allocate_sequence(target) == 4, "Wrong attached prefix length");
  require(target.block_table().size() == 2 && target.block_table()[0] == shared &&
              blocks.get_block(shared).ref_count == 2 &&
              blocks.get_block(shared).used_tokens == 4 &&
              blocks.free_block_count() == 2,
          "Allocation changed the existing full prefix");

  // Both requests diverge after the full shared prefix into private tails.
  source.append_token(5);
  target.append_token(6);
  blocks.append_slot(source);
  blocks.append_slot(target);
  require(source.block_table()[1] != target.block_table()[1],
          "Tails are shared");
  require(blocks.get_block(shared).used_tokens == 4,
          "Shared prefix was modified");
  rejects([&] { blocks.append_slot(target); });
  blocks.free_sequence(source);
  require(blocks.get_block(shared).ref_count == 1,
          "Source freed target's prefix");
  blocks.free_sequence(target);
  blocks.free_sequence(target); // Empty sequence cleanup is harmless.
  require(blocks.free_block_count() == 4,
          "Shared sequence cleanup leaked blocks");
  for (size_t i = 0; i < 4; ++i)
    require(blocks.get_block(i).used_tokens == 0,
            "Reclaimed block retains occupancy");
}

static void test_cache_owner_lifetime() {
  BlockManager blocks(1, 4);
  Sequence source(1, {1, 2, 3, 4}, 2, -1);
  blocks.allocate_sequence(source);
  const size_t id = source.block_table()[0];
  blocks.incref(id); // Simulate a cache entry retaining this computed block.
  blocks.free_sequence(source);
  require(blocks.free_block_count() == 0 && blocks.get_block(id).used_tokens == 4,
          "Source cleanup invalidated the cache owner's block");
  Sequence target(2, {1, 2, 3, 4, 5}, 2, -1);
  blocks.attach_shared_block(target, id);
  blocks.decref(id); // Evict the cache entry while the request still owns it.
  require(blocks.get_block(id).ref_count == 1, "Eviction freed an active block");
  blocks.free_sequence(target);
  require(blocks.free_block_count() == 1, "Retained cache block leaked");
}

static void test_published_block_release() {
  BlockManager blocks(2, 4);
  Sequence source(1, {1, 2, 3, 4}, 2, -1);
  Sequence target(2, {1, 2, 3, 4, 5}, 2, -1);
  blocks.allocate_sequence(source);
  // Metadata-only fixture simulating a successful forward.
  blocks.publish_completed(source, "test-model");
  const size_t id = source.block_table()[0];
  const auto hash = blocks.get_block(id).prefix_hash;
  require(hash.has_value(), "Publication did not set hash");
  blocks.attach_shared_block(target, id);

  blocks.free_sequence(source);
  const KVBlock& shared = blocks.get_block(id);
  require(shared.ref_count == 1 &&
              shared.prefix_hash == hash && shared.token_ids == source.tokens(),
          "Nonfinal release cleared published metadata");

  blocks.free_sequence(target);
  require(shared.ref_count == 0 && shared.used_tokens == 4 &&
              shared.prefix_hash == hash && shared.token_ids == source.tokens(),
          "Final release discarded cached metadata");
  require(blocks.free_block_count() == 2, "Published block was not reclaimed");
  rejects([&] { blocks.decref(id); });
  require(blocks.free_block_count() == 2, "Double release changed free list");

  const size_t unused = blocks.allocate_block();
  require(unused != id && shared.prefix_hash == hash, "Evicted prefix despite unused capacity");
  Sequence replacement(3, {5, 6, 7, 8}, 2, -1);
  blocks.allocate_sequence(replacement);
  require(replacement.block_table()[0] == id, "Fixture did not recycle block");
  require(!shared.prefix_hash && shared.token_ids.empty() && shared.ref_count == 1,
          "Normal allocation did not clear old cache metadata");
  blocks.publish_completed(replacement, "test-model");
  require(blocks.get_block(id).token_ids == replacement.tokens(),
          "Recycled block retained old token metadata");
  blocks.free_sequence(replacement);
  blocks.free_block(unused);
}

static void test_invalid_attachment() {
  BlockManager blocks(6, 4);
  Sequence source(1, {1, 2, 3, 4, 5}, 3, -1);
  blocks.allocate_sequence(source);
  const size_t full = source.block_table()[0],
               partial = source.block_table()[1];
  Sequence target(2, std::vector<int>(8, 1), 3, -1);
  rejects([&] { blocks.attach_shared_block(target, partial); });
  rejects([&] { blocks.attach_shared_block(target, 5); });
  rejects([&] { blocks.attach_shared_block(target, 6); });
  rejects([&] { blocks.attach_shared_block(source, full); }); // Partial tail.
  blocks.attach_shared_block(target, full);
  rejects(
      [&] { blocks.attach_shared_block(target, full); }); // Duplicate mapping.
  require(target.block_table().size() == 1 &&
              blocks.get_block(full).ref_count == 2,
          "Rejected attachment changed ownership");
  Sequence exact(4, {1, 2, 3, 4}, 1, -1);
  rejects([&] { blocks.attach_shared_block(exact, full); });
  Sequence short_prompt(3, {1, 2, 3}, 3, -1);
  rejects([&] { blocks.attach_shared_block(short_prompt, full); });
  Sequence running(4, std::vector<int>(4, 1), 3, -1);
  running.set_status(SequenceStatus::RUNNING);
  rejects([&] { blocks.attach_shared_block(running, full); });
  blocks.free_sequence(source);
  blocks.free_sequence(target);
  require(blocks.free_block_count() == 6, "Invalid-attachment fixture leaked");
}

static void test_capacity_and_boundaries() {
  rejects([] { BlockManager invalid(1, 0); });
  BlockManager empty(0, 4);
  rejects([&] { empty.allocate_block(); });
  BlockManager blocks(2, 4);
  Sequence too_large(1, std::vector<int>(9, 1), 3, -1);
  rejects([&] { blocks.allocate_sequence(too_large); });
  require(too_large.block_table().empty() && blocks.free_block_count() == 2,
          "Failed allocation changed state");
  Sequence seq(2, std::vector<int>(7, 1), 3, -1);
  blocks.allocate_sequence(seq);
  require(blocks.get_block(seq.block_table()[0]).used_tokens == 4 &&
              blocks.get_block(seq.block_table()[1]).used_tokens == 3,
          "Wrong occupancy");
  seq.append_token(2);
  blocks.append_slot(seq); // Fill the partial tail, with no free blocks.
  seq.append_token(3);
  const auto table = seq.block_table();
  rejects([&] { blocks.append_slot(seq); }); // Boundary needs a new block.
  require(seq.block_table() == table && blocks.free_block_count() == 0,
          "Failed append changed state");
  blocks.free_sequence(seq);
  const size_t reused = blocks.allocate_block();
  require(blocks.get_block(reused).used_tokens == 0 &&
              blocks.get_block(reused).ref_count == 1,
          "Reused block was not reset");
  blocks.decref(reused);
  require(blocks.free_block_count() == 2, "Capacity fixture leaked");
}

static void test_cached_allocation() {
  for (bool inactive : {false, true}) {
    BlockManager blocks(4, 4);
    Sequence source(1, {1, 2, 3, 4, 5, 6, 7, 8}, 2, -1);
    blocks.allocate_sequence(source);
    blocks.publish_completed(source, "model"); // Simulated completed K/V.
    const auto prefix = source.block_table();
    if (inactive)
      blocks.free_sequence(source);

    Sequence target(2, {1, 2, 3, 4, 5, 6, 7, 8, 9}, 2, -1);
    require(blocks.allocate_sequence(target, "model") == 8,
            "Expected two cached blocks");
    require(target.block_table().size() == 3 &&
                target.block_table()[0] == prefix[0] &&
                target.block_table()[1] == prefix[1], "Wrong cached mapping");
    require(blocks.free_block_count() == 1, "Wrong free capacity after hit");
    require(blocks.get_block(prefix[0]).ref_count == (inactive ? 1u : 2u),
            "Wrong cached reference count");
    const size_t tail = target.block_table()[2];
    require(blocks.get_block(tail).ref_count == 1 &&
                blocks.get_block(tail).used_tokens == 1,
            "Suffix must be private with one reserved token");
    rejects([&] { blocks.allocate_sequence(target, "model"); });
    target.append_token(10);
    blocks.append_slot(target);
    require(blocks.get_block(prefix[0]).used_tokens == 4 &&
                blocks.get_block(tail).used_tokens == 2,
            "Appending modified shared prefix");
    blocks.free_sequence(target);
    blocks.free_sequence(source);
    require(blocks.free_block_count() == 4, "Cached allocation leaked blocks");
  }
}

static void test_cache_misses() {
  BlockManager blocks(8, 4);
  Sequence source(1, {1, 2, 3, 4, 5, 6, 7, 8}, 2, -1);
  blocks.allocate_sequence(source);
  blocks.publish_completed(source, "model");
  const size_t first = source.block_table()[0];

  Sequence changed_tail(2, {1, 2, 3, 4, 9, 6, 7, 8}, 2, -1);
  require(blocks.allocate_sequence(changed_tail, "model") == 4,
          "Lookup did not stop at first miss");
  blocks.free_sequence(changed_tail);

  Sequence changed_prefix(3, {9, 2, 3, 4, 5, 6, 7, 8}, 2, -1);
  require(blocks.allocate_sequence(changed_prefix, "model") == 0,
          "Reused block after different preceding context");
  blocks.free_sequence(changed_prefix);

  Sequence other_model(4, source.tokens(), 2, -1);
  require(blocks.allocate_sequence(other_model, "other-model") == 0,
          "Reused another model's cache");
  blocks.free_sequence(other_model);

  // Force a candidate with matching hash but different stored tokens.
  blocks.get_block(first).token_ids[0] = 99;
  Sequence collision(5, source.tokens(), 2, -1);
  require(blocks.allocate_sequence(collision, "model") == 0,
          "Hash match bypassed token verification");
  blocks.free_sequence(collision);
  blocks.get_block(first).token_ids[0] = 1;
  blocks.free_sequence(source);
}

static void test_cache_rollback() {
  for (bool inactive : {false, true}) {
    BlockManager blocks(2, 4);
    Sequence source(1, {1, 2, 3, 4, 5, 6, 7, 8}, 2, -1);
    blocks.allocate_sequence(source);
    blocks.publish_completed(source, "model");
    const auto ids = source.block_table();
    if (inactive)
      blocks.free_sequence(source);
    Sequence target(2, {1, 2, 3, 4, 5, 6, 7, 8, 9}, 2, -1);
    for (int attempt = 0; attempt < 2; ++attempt) {
      rejects([&] { blocks.allocate_sequence(target, "model"); });
      require(target.block_table().empty() &&
                  blocks.free_block_count() == (inactive ? 2u : 0u),
              "Failed suffix allocation did not restore capacity");
      for (size_t id : ids)
        require(blocks.get_block(id).ref_count == (inactive ? 0u : 1u) &&
                    blocks.get_block(id).prefix_hash.has_value(),
                "Rollback damaged cached ownership or metadata");
    }
    blocks.free_sequence(source);
    const size_t a = blocks.allocate_block();
    const size_t b = blocks.allocate_block();
    require(a != b && blocks.free_block_count() == 0, "Duplicate free-list ID");
    blocks.decref(a);
    blocks.decref(b);
  }
}

int main() {
  try {
    test_lifetime();
    test_shared_prefix();
    test_cache_owner_lifetime();
    test_published_block_release();
    test_invalid_attachment();
    test_capacity_and_boundaries();
    test_cached_allocation();
    test_cache_misses();
    test_cache_rollback();
    std::cout << "PASS: block ownership, shared prefixes, private tails, "
                 "rejection and reuse\n";
  } catch (const std::exception &error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
