#include "kv_cache.h"
#include <cassert>

void KVCache::clear() {
  k.data.clear();
  k.shape.clear();
  v.data.clear();
  v.shape.clear();
}

size_t KVCache::seq_len() const {
  if(k.shape.empty())
    return 0;
  return k.shape[0];
}

void KVCache::append(const Tensor& new_k, const Tensor& new_v) {

  assert(new_k.shape.size() == 3);
  assert(new_v.shape.size() == 3);

  assert(new_k.shape == new_v.shape);

  //First insertion: usually prefill
  if(k.data.empty()) {
    k = new_k;
    v = new_v;
    return;
  }

  //Existing cache must have same [heads, dim]

  assert(k.shape[1] == new_k.shape[1]);
  assert(k.shape[2] == new_k.shape[2]);
  
  size_t new_tokens = new_k.shape[0];

  k.data.insert(
      k.data.end(),
      new_k.data.begin(),
      new_k.data.end()
  );

  
  v.data.insert(
      v.data.end(),
      new_v.data.begin(),
      new_v.data.end()
  );

  k.shape[0] += new_tokens;
  v.shape[0] += new_tokens;

}
