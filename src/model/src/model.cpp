#include "model.h"
#include "ops.h"
#include "../../kv/paged_kv_cache.h"
#include "../../kv/block_manager.h"
#include "../../engine/sequence.h"
#include "../../engine/batch.h"
#include <utility>
#include <stdexcept>
#include <algorithm>
#include <unordered_set>

Qwen3Model::Qwen3Model(Qwen3Weights weights)
  : weights_(std::move(weights)) {}

Tensor Qwen3Model::prefill(
     Sequence& seq,
     BlockManager& blocks,
     PagedKVCache& cache
  ) {

  blocks.allocate_sequence(seq);

  return forward(
      seq.tokens(),
      seq,
      blocks,
      cache,
      true
      );
}


Tensor Qwen3Model::decode_batch(
    const BatchDecode& batch_decode,
    BlockManager& blocks,
    PagedKVCache& cache
) {
    if (batch_decode.seqs.empty()) {
        throw std::runtime_error("Cannot decode empty batch");
    }
    if (weights_.layers.size() != QwenConfig::num_layers)
        throw std::runtime_error("layer count mismatch: weights vs QwenConfig");
    if (cache.block() != blocks.block_size() ||
        cache.num_blocks() != blocks.total_block_count() ||
        cache.num_layers() != QwenConfig::num_layers ||
        cache.num_kv_heads() != QwenConfig::num_kv_heads ||
        cache.head_dim() != QwenConfig::head_dim)
        throw std::runtime_error("Batched decode cache configuration mismatch");
    if (weights_.token_embeddings.shape.size() != 2)
        throw std::runtime_error("Invalid embedding shape");

    std::vector<int> last_tokens;
    std::vector<size_t> positions;
    last_tokens.reserve(batch_decode.seqs.size());
    positions.reserve(batch_decode.seqs.size());
    std::unordered_set<const Sequence*> seen_sequences;
    std::unordered_set<uint64_t> seen_ids;
    std::unordered_set<size_t> seen_blocks;

    size_t blocks_req = 0;

    // Step 1: Collect metadata and count required blocks
    for (Sequence* seq : batch_decode.seqs) {
        if (seq == nullptr)
            throw std::runtime_error("Null sequence in decode batch");
        if (!seen_sequences.insert(seq).second || !seen_ids.insert(seq->id()).second)
            throw std::runtime_error("Duplicate sequence in decode batch");
        if (seq->is_finished() || seq->num_generated_tokens() == 0 ||
            seq->block_table().empty())
            throw std::runtime_error("Decode requires an unfinished, prefilled sequence with a pending token");
        if (seq->last_token() < 0 ||
            static_cast<size_t>(seq->last_token()) >= weights_.token_embeddings.shape[0])
            throw std::runtime_error("Invalid decode token ID");
        last_tokens.push_back(seq->last_token());

        const size_t position = seq->length() - 1;
        positions.push_back(position);

        const size_t logical_block =
            position / blocks.block_size();

        // Exactly positions[b] tokens must already be cached. Validate all
        // requests before reserving any slots, including the final partial block.
        const size_t expected_blocks = position / blocks.block_size() +
            (position % blocks.block_size() != 0);
        if (seq->block_table().size() != expected_blocks)
            throw std::runtime_error("KV block table does not match cached prefix");
        for (size_t logical = 0; logical < expected_blocks; ++logical) {
            const size_t physical = seq->block_table()[logical];
            const KVBlock& block = blocks.get_block(physical);
            if (!seen_blocks.insert(physical).second || block.ref_count != 1)
                throw std::runtime_error("Expected distinct single-owner KV blocks");
            const size_t expected_used = std::min(
                blocks.block_size(), position - logical * blocks.block_size());
            if (block.used_tokens != expected_used)
                throw std::runtime_error("KV slot already reserved or skipped");
        }

        if (logical_block == seq->block_table().size()) {
            ++blocks_req;
        }
    }

    // Step 2: Check capacity before allocating anything
    if (blocks_req > blocks.free_block_count()) {
        throw std::runtime_error("Insufficient KV blocks for batch");
    }

    // Step 3: Reserve the current token's KV slot
    // Allocate table storage first so vector growth cannot leave earlier
    // requests with reserved slots if a later table allocation fails.
    for (Sequence* seq : batch_decode.seqs) {
        if ((seq->length() - 1) % blocks.block_size() == 0)
            seq->block_table().reserve(seq->block_table().size() + 1);
    }
    for (Sequence* seq : batch_decode.seqs) {
        blocks.append_slot(*seq);
    }

    // Step 4: Run all sequences through one batched forward
    return forward_batch(
        last_tokens,
        positions,
        batch_decode.seqs,
        blocks,
        cache
    );
}

Tensor Qwen3Model::forward_batch(
    const std::vector<int>& token_ids,
    const std::vector<size_t>& positions,
    const std::vector<Sequence*>& seqs,
    BlockManager& blocks,
    PagedKVCache& cache
  ) {

  const size_t B = seqs.size();

  if (weights_.layers.size() != QwenConfig::num_layers)
    throw std::runtime_error("layer count mismatch: weights vs QwenConfig");

  if(token_ids.size() != B || positions.size() != B) {
    throw std::runtime_error("batch metadata size mismatch");
  }

  Tensor x = embedding(token_ids, weights_.token_embeddings);

  for (size_t layer_idx = 0; layer_idx < weights_.layers.size(); ++layer_idx)
  {

          const auto& layer = weights_.layers[layer_idx];

          // [B, 1024]
          Tensor h = rms_norm( x, layer.input_norm, QwenConfig::rms_eps );

          // [B, 2048]
          Tensor q = linear(h, layer.q_proj);

          // [B, 1024]
          Tensor k = linear(h, layer.k_proj);
          Tensor v = linear(h, layer.v_proj);

          // [B, 16, 128]
          q = reshape_heads( q, QwenConfig::num_heads, QwenConfig::head_dim );

          // [B, 8, 128]
          k = reshape_heads( k, QwenConfig::num_kv_heads, QwenConfig::head_dim );

          v = reshape_heads( v, QwenConfig::num_kv_heads, QwenConfig::head_dim );

          // QK norm and one absolute rotary position per sequence.
          q = rms_norm(q, layer.q_norm, QwenConfig::rms_eps);
          k = rms_norm(k, layer.k_norm, QwenConfig::rms_eps);

          q = apply_rope_batch(q, QwenConfig::rope_theta, positions);
          k = apply_rope_batch(k, QwenConfig::rope_theta, positions);

          for(size_t b = 0; b<B; ++b) {
            const size_t pos = positions[b];
            const auto& table = seqs[b]->block_table();

            const size_t logical_block = pos / blocks.block_size();
            if (logical_block >= table.size()) {
                  throw std::runtime_error("Missing KV block");
            }

            const size_t physical_block = table[logical_block];
            const size_t slot = pos % blocks.block_size();

            cache.write_token(
                layer_idx, physical_block, slot, k, v, b
            );
          }

          Tensor attn = paged_gqa_attn_batch( q, cache, seqs, layer_idx, positions);

          attn = merge_heads(attn);
          attn = linear(attn, layer.o_proj);
          x = add(x, attn);


          Tensor m    = rms_norm(x, layer.post_attn_norm, QwenConfig::rms_eps);
          Tensor gate = silu(linear(m, layer.gate_proj));
          Tensor up   = linear(m, layer.up_proj);
          Tensor mlp  = linear(multiply(gate, up), layer.down_proj);
          x = add(x, mlp);
      }

      x = rms_norm(x, weights_.final_norm, QwenConfig::rms_eps);
      return linear(x, weights_.token_embeddings);
}

Tensor Qwen3Model::decode(
    Sequence& seq,
    BlockManager& blocks,
    PagedKVCache& cache

    ) {

  blocks.append_slot(seq);

  return forward(
      {seq.last_token()},
      seq,
      blocks,
      cache,
      false
      );
}

Tensor Qwen3Model::forward(
    const std::vector<int>& token_ids,
    Sequence& seq,
    BlockManager& blocks,
    PagedKVCache& cache,
    bool is_prefill)
{
  if (weights_.layers.size() != QwenConfig::num_layers) {
    throw std::runtime_error("layer count mismatch: weights vs QwenConfig");
  }

  const size_t block_size = blocks.block_size();
  const size_t start_pos  = is_prefill ? 0 : seq.length() - 1;
  const auto&  block_table = seq.block_table();

  Tensor x = embedding(token_ids, weights_.token_embeddings);   // [T, H]

  for (size_t layer_idx = 0; layer_idx < weights_.layers.size(); ++layer_idx) {
    const auto& layer = weights_.layers[layer_idx];

    // ---------- Attention block ----------
    Tensor h = rms_norm(x, layer.input_norm, QwenConfig::rms_eps);

    Tensor q = linear(h, layer.q_proj);
    Tensor k = linear(h, layer.k_proj);
    Tensor v = linear(h, layer.v_proj);

    q = reshape_heads(q, QwenConfig::num_heads,    QwenConfig::head_dim);
    k = reshape_heads(k, QwenConfig::num_kv_heads, QwenConfig::head_dim);
    v = reshape_heads(v, QwenConfig::num_kv_heads, QwenConfig::head_dim);

    // Qwen3 QK-norm, then positional rotation (Q and K only)
    q = rms_norm(q, layer.q_norm, QwenConfig::rms_eps);
    k = rms_norm(k, layer.k_norm, QwenConfig::rms_eps);
    q = apply_rope(q, QwenConfig::rope_theta, start_pos);
    k = apply_rope(k, QwenConfig::rope_theta, start_pos);

    // Save new K/V into the paged cache BEFORE attending
    for (size_t i = 0; i < token_ids.size(); ++i) {
      const size_t pos            = start_pos + i;
      const size_t physical_block = block_table[pos / block_size];
      const size_t slot           = pos % block_size;
      cache.write_token(layer_idx, physical_block, slot, k, v, i);
    }

    Tensor attn = paged_gqa_attn(q, cache, seq, layer_idx, start_pos);
    attn = merge_heads(attn);
    attn = linear(attn, layer.o_proj);
    x = add(x, attn);                                   // residual

    // ---------- MLP block (SwiGLU) ----------
    Tensor m    = rms_norm(x, layer.post_attn_norm, QwenConfig::rms_eps);
    Tensor gate = silu(linear(m, layer.gate_proj));
    Tensor up   = linear(m, layer.up_proj);
    Tensor mlp  = linear(multiply(gate, up), layer.down_proj);
    x = add(x, mlp);                                    // residual
  }

  x = rms_norm(x, weights_.final_norm, QwenConfig::rms_eps);
  return linear(x, weights_.token_embeddings);          // [T, vocab] (tied embeddings)
}
