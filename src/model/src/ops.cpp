#include "ops.h"
#include <cassert>
#include <cmath>
#include <vector>
#include <algorithm>
#include <stdexcept>

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

Tensor linear(const Tensor& x, const Tensor& w){
  size_t M = x.shape[0];
  size_t K = x.shape[1];
  size_t N = w.shape[0];

  Tensor out;
  out.shape = {M, N};
  out.data.resize(M * N, 0.0f);
  
  cblas_sgemm(
      CblasRowMajor,
      CblasNoTrans,
      CblasTrans,
      M, N, K,
      1.0f,
      x.data.data(), K,
      w.data.data(), K,
      0.0f,
      out.data.data(), N
      );

  return out;

}

Tensor rms_norm(
    const Tensor& x,
    const Tensor& weight,
    float eps
) {
    size_t dim = x.shape.back();
    size_t rows = x.data.size() / dim;

    Tensor out;
    out.shape = x.shape;
    out.data.resize(x.data.size());

    for (size_t r = 0; r < rows; ++r) {
        float mean_sq = 0.0f;

        for (size_t d = 0; d < dim; ++d) {
            float v = x.data[r * dim + d];
            mean_sq += v * v;
        }

        mean_sq /= dim;
        float scale = 1.0f / std::sqrt(mean_sq + eps);

        for (size_t d = 0; d < dim; ++d) {
            out.data[r * dim + d] =
                x.data[r * dim + d] *
                scale *
                weight.data[d];
        }
    }

    return out;
}

Tensor embedding(
    const std::vector<int>& token_ids,
    const Tensor& weight
    ) {

  size_t seq_len = token_ids.size();
  size_t hidden = weight.shape[1];

  Tensor out;
  out.shape = {seq_len, hidden};
  out.data.resize(seq_len * hidden);

  for(size_t s = 0; s<seq_len; ++s){
    int token = token_ids[s];

    if(token<0 || (size_t)token>= weight.shape[0])
      throw std::runtime_error("invalid token_id");

    for(size_t d = 0; d<hidden; ++d){
      out.data[s*hidden + d] = weight.data[token * hidden + d];
    }
  }
  return out;
}

Tensor reshape_heads(
    const Tensor& x,
    size_t num_heads,
    size_t head_dim
) {
    if (x.shape.size() != 2)
        throw std::runtime_error("reshape_heads expects 2D tensor");

    size_t seq_len = x.shape[0];

    if (x.shape[1] != num_heads * head_dim)
        throw std::runtime_error("Invalid head dimensions");

    Tensor out = x;   // copy for now
    out.shape = {seq_len, num_heads, head_dim};

    return out;
}

Tensor apply_rope(const Tensor& x, float theta, size_t start_pos) {
    if (x.shape.size() != 3)
        throw std::runtime_error("RoPE expects [seq, heads, head_dim]");

    size_t seq = x.shape[0];
    size_t heads = x.shape[1];
    size_t dim = x.shape[2];

    if (dim % 2 != 0)
        throw std::runtime_error("RoPE head_dim must be even");

    Tensor out = x;

    size_t half = dim / 2;

    for (size_t s = 0; s < seq; ++s) {

        for (size_t h = 0; h < heads; ++h) {

            for (size_t i = 0; i < half; ++i) {

                float freq =
                    1.0f / std::pow(
                        theta,
                        (2.0f * i) / dim
                    );

                float angle = (start_pos + s) * freq;

                float c = std::cos(angle);
                float sin = std::sin(angle);

                size_t base = (s * heads + h) * dim;

                float x1 = x.data[base + i];
                float x2 = x.data[base + i + half];

                out.data[base + i] =
                    x1 * c - x2 * sin;

                out.data[base + i + half] =
                    x2 * c + x1 * sin;
            }
        }
    }

    return out;
}

Tensor apply_rope_batch(
    const Tensor& x,
    float theta,
    const std::vector<size_t>& positions
) {
    if (x.shape.size() != 3 || positions.size() != x.shape[0])
        throw std::runtime_error("Batched RoPE expects [B, heads, dim] and B positions");

    const size_t batch = x.shape[0];
    const size_t heads = x.shape[1];
    const size_t dim = x.shape[2];
    if (heads == 0 || dim == 0 || dim % 2 != 0 ||
        x.data.size() != batch * heads * dim)
        throw std::runtime_error("Invalid batched RoPE tensor");

    Tensor out = x;
    const size_t half = dim / 2;
    for (size_t b = 0; b < batch; ++b) {
        for (size_t h = 0; h < heads; ++h) {
            const size_t base = (b * heads + h) * dim;
            for (size_t i = 0; i < half; ++i) {
                const float freq = 1.0f / std::pow(theta, (2.0f * i) / dim);
                const float angle = positions[b] * freq;
                const float c = std::cos(angle);
                const float s = std::sin(angle);
                const float x1 = x.data[base + i];
                const float x2 = x.data[base + i + half];
                out.data[base + i] = x1 * c - x2 * s;
                out.data[base + i + half] = x2 * c + x1 * s;
            }
        }
    }
    return out;
}

// Attention QKV = softmax(QK).T * V

Tensor causal_gqa_attention(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v
) {

  //q(size) = (seq, q_heads, dim)
  //k(size) = (seq, kv_heads, dim)
  size_t q_len = q.shape[0];
  size_t kv_len = k.shape[0];

  size_t q_heads = q.shape[1];
  size_t kv_heads = k.shape[1];
  size_t dim = q.shape[2];

  size_t groups = q_heads / kv_heads;

  size_t prefix_len = kv_len - q_len;

  Tensor out;
  out.shape = {q_len, q_heads, dim};
  out.data.resize(q_len * q_heads * dim, 0.0f);

  float scale = 1.0f / std::sqrt(static_cast<float>(dim));

  
  assert(k.shape[0] == v.shape[0]);
  assert(k.shape[1] == v.shape[1]);
  assert(k.shape[2] == v.shape[2]);

  assert(kv_len >= q_len);
  assert(q_heads % kv_heads == 0);


  for(size_t i=0; i<q_len; ++i){

    for(size_t h = 0; h<q_heads; ++h){

      size_t kv_h = h / groups;

      size_t absolute_q_pos = prefix_len + i;

      size_t attend_len = absolute_q_pos + 1;

      std::vector<float> scores(attend_len);

      // QK^T
      for(size_t j=0; j < attend_len; ++j){
        float score = 0.0f;

        for(size_t d=0; d<dim; ++d){
          size_t q_idx = (i * q_heads + h) * dim + d;
          size_t k_idx = (j * kv_heads + kv_h) * dim + d;

          score += q.data[q_idx] * k.data[k_idx];
        }
        scores[j] = scale * score;
      }

      //stable softmax
      float max_score = *std::max_element(scores.begin(), scores.end());

      float sum = 0.0f;

      for(float& s: scores){
        s = std::exp(s-max_score);
        sum += s;
      }

      for(float& s: scores)
        s /= sum;

      for(size_t d = 0; d<dim; ++d){
        float value = 0.0f;

        for(size_t j=0; j < attend_len; ++j) {
          size_t v_idx = (j * kv_heads + kv_h) * dim + d;

          value += scores[j] * v.data[v_idx];
        }

        size_t out_idx = (i * q_heads + h) * dim + d;

        out.data[out_idx] = value;
      }
    }
  }

  return out;
}

Tensor merge_heads(const Tensor& x) {
  if (x.shape.size() != 3)
    throw std::runtime_error("merge_heads expects [seq, heads, dim]");

  size_t seq = x.shape[0];
  size_t heads = x.shape[1];
  size_t dim = x.shape[2];

  Tensor out = x;
  out.shape = {seq, heads * dim};
  return out;
}

Tensor add(const Tensor& a, const Tensor& b){
  if(a.shape != b.shape)
    throw std::runtime_error("add: shape mismatch");

  Tensor out;
  out.shape = a.shape;
  out.data.resize(a.data.size());

  for(size_t i=0; i<a.data.size(); ++i)
    out.data[i] = a.data[i] + b.data[i];

  return out;
}



Tensor silu(const Tensor& x) {
    Tensor out;
    out.shape = x.shape;
    out.data.resize(x.data.size());

    for (size_t i = 0; i < x.data.size(); ++i) {
        float v = x.data[i];
        out.data[i] = v / (1.0f + std::exp(-v));
    }

    return out;
}

Tensor multiply(const Tensor& a, const Tensor& b) {
    if (a.shape != b.shape)
        throw std::runtime_error("multiply: shape mismatch");

    Tensor out;
    out.shape = a.shape;
    out.data.resize(a.data.size());

    for (size_t i = 0; i < a.data.size(); ++i)
        out.data[i] = a.data[i] * b.data[i];

    return out;
}

Tensor paged_gqa_attn_batch(
    const Tensor& q,
    const PagedKVCache& cache,
    const std::vector<Sequence*>& seqs,
    size_t layer_idx,
    const std::vector<size_t>& positions
  ) {
  if(q.shape.size() != 3) throw std::runtime_error("Expected Q [B, heads, dim]");

  const size_t B = seqs.size();

  if(q.shape[0] != B || positions.size() != B) throw std::runtime_error("Batch metadata mismatch");

  const size_t heads = q.shape[1];
  const size_t dim = q.shape[2];
  const size_t row_size = heads * dim;
  if (heads == 0 || dim != cache.head_dim() ||
      cache.num_kv_heads() == 0 || heads % cache.num_kv_heads() != 0 ||
      cache.block() == 0 || layer_idx >= cache.num_layers() ||
      q.data.size() != B * row_size)
    throw std::runtime_error("Invalid batched attention tensor or cache");

  for (size_t b = 0; b < B; ++b) {
    if (seqs[b] == nullptr || positions[b] >= seqs[b]->length())
      throw std::runtime_error("Invalid batched attention sequence or position");
    if (positions[b] / cache.block() >= seqs[b]->block_table().size())
      throw std::runtime_error("Missing KV block for batched attention");
  }

  Tensor out;
  out.shape = { B, heads, dim };
  out.data.resize(B * row_size);

  for(size_t b = 0; b<B; ++b) {
    Tensor q_row;
    q_row.shape = {1, heads, dim};

    const size_t offset = b * row_size;

    q_row.data.assign( q.data.begin() + offset, q.data.begin() + offset + row_size );

    Tensor attn_row = paged_gqa_attn(q_row, cache, *seqs[b], layer_idx, positions[b] );

    std::copy( attn_row.data.begin(), attn_row.data.end(), out.data.begin() + offset );
  }

  return out;
}

Tensor paged_gqa_attn(
    const Tensor& q,
    const PagedKVCache& cache,
    const Sequence& seq,
    size_t layer_idx,
    size_t start_pos
  ) {

  if (q.shape.size() != 3)
    throw std::runtime_error("paged_gqa_attn expects q=[T,H,D]");
  const size_t q_len = q.shape[0];
  const size_t q_heads = q.shape[1];
  const size_t head_dim = q.shape[2];
  const size_t kv_heads = cache.num_kv_heads();
  const size_t  blk_size = cache.block();
  if (q_heads == 0 || kv_heads == 0 || q_heads % kv_heads != 0)
    throw std::runtime_error("invalid GQA head dimensions");
  if (head_dim != cache.head_dim())
    throw std::runtime_error("paged_gqa_attn head dimension mismatch");
  if (start_pos + q_len > seq.length())
    throw std::runtime_error("paged_gqa_attn query range exceeds sequence");
  const size_t group = q_heads / kv_heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const auto& blk_table = seq.block_table();

  Tensor out;
  out.shape = {q_len, q_heads, head_dim};
  out.data.assign(q_len * q_heads * head_dim, 0.0f);

  std::vector<float> scores;

  for(size_t query_idx = 0; query_idx<q_len; ++query_idx) {

    const size_t attend_len = start_pos + query_idx + 1;
    scores.resize(attend_len);

    for(size_t kv_head = 0; kv_head<kv_heads; ++kv_head) {

      for(size_t group_idx = 0; group_idx<group; ++group_idx) {

        const size_t q_head = kv_head * group + group_idx;

        const float* q_vec = &q.data[(query_idx * q_heads + q_head) * head_dim ];

        float max_score = -INFINITY;

        for(size_t pos = 0; pos<attend_len; ++pos) {
            const float* k_vec = cache.k_ptr(layer_idx, blk_table[pos / blk_size], pos % blk_size, kv_head);

            float sum = 0.0f;

            for(size_t i = 0; i<head_dim; ++i) sum += q_vec[i] * k_vec[i];

            scores[pos] = sum * scale;
            max_score = std::max(max_score, scores[pos]);
        }

        float exp_sum = 0.0f;
        for( size_t pos = 0; pos < attend_len; ++pos) {
          scores[pos] = std::exp(scores[pos] - max_score);
          exp_sum += scores[pos];
        }

        float* out_vec = &out.data[(query_idx * q_heads + q_head) * head_dim ];

        for(size_t pos = 0; pos < attend_len; ++pos) {
          const float weight = scores[pos] / exp_sum;
          const float* v_vec = cache.v_ptr(layer_idx, blk_table[pos / blk_size], pos % blk_size, kv_head);

          for (size_t i=0; i<head_dim; ++i) out_vec[i] += weight * v_vec[i];
        }


      }

    }

  }

  return out;

}
