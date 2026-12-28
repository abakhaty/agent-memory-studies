#include "ggml-backend.h"
#include "llama.h"
#include <algorithm>
#include <cstring>
#include <vector>
static llama_model *m;
static llama_context *ctx;
static const llama_vocab *v;
static void logging(ggml_log_level l, const char *s, void *) {
  if (l == GGML_LOG_LEVEL_ERROR)
    fprintf(stderr, "%s", s);
}
extern "C" {
int setup(const char *file, int threads, int size) {
  llama_log_set(logging, nullptr);
  ggml_backend_load_all_from_path("llama-b13705");
  llama_backend_init();
  auto mp = llama_model_default_params();
  mp.n_gpu_layers = 0;
  m = llama_model_load_from_file(file, mp);
  if (!m)
    return -1;
  v = llama_model_get_vocab(m);
  auto cp = llama_context_default_params();
  cp.n_ctx = size;
  cp.n_batch = 768;
  cp.n_ubatch = 768;
  cp.kv_unified = true;
  cp.n_seq_max = 48;
  cp.n_threads = threads;
  cp.n_threads_batch = threads;
  cp.embeddings = false;
  cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
  cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
  ctx = llama_init_from_model(m, cp);
  if (ctx)
    llama_set_embeddings_nextn(ctx, true, true);
  return ctx ? llama_model_n_embd_out(m) : -2;
}
int vocab() { return llama_vocab_n_tokens(v); }
int bos() { return llama_vocab_bos(v); }
int tok(const char *s, int len, int *out, int cap, int special) {
  return llama_tokenize(v, s, len, out, cap, false, special);
}
int piece(int id, char *dest, int sz) {
  return llama_token_to_piece(v, id, dest, sz, 0, true);
}
int stop(int id) { return llama_vocab_is_eog(v, id); }
void reset() { llama_memory_clear(llama_get_memory(ctx), true); }
int decode(int *ids, int n, int offset, int start, float *hidden,
           float *logits) {
  if (n < 1 || n > 128 || start < 0 || start >= n)
    return -1;
  auto b = llama_batch_init(n, 0, 1);
  b.n_tokens = n;
  for (int i = 0; i < n; i++) {
    b.token[i] = ids[i];
    b.pos[i] = offset + i;
    b.n_seq_id[i] = 1;
    b.seq_id[i][0] = 0;
    b.logits[i] = i >= start;
  }
  int rc = llama_decode(ctx, b);
  llama_batch_free(b);
  if (rc)
    return rc;
  for (int j = start; j < n; j++) {
    auto h = llama_get_embeddings_nextn_ith(ctx, j);
    auto z = llama_get_logits_ith(ctx, j);
    if (!h || !z)
      return -3;
    std::copy_n(h, llama_model_n_embd_out(m),
                hidden + (j - start) * llama_model_n_embd_out(m));
    std::copy_n(z, vocab(), logits + (j - start) * vocab());
  }
  return 0;
}
void finish() {
  llama_free(ctx);
  llama_model_free(m);
  llama_backend_free();
}
}
#include <cmath>
extern "C" void fork_seq(int src, int dst) {
  llama_memory_seq_cp(llama_get_memory(ctx), src, dst, 0, -1);
}
// Record the full next-token distribution's Shannon entropy, top probability,
// and top-two logit gap before appending each greedy token.
extern "C" int batch_step(int n, int *ids, int *pos, int *seq, int *emit,
                          int measure, int *greedy, double *features) {
  auto b = llama_batch_init(n, 0, 1);
  b.n_tokens = n;
  std::vector<int> ix;
  for (int i = 0; i < n; i++) {
    b.token[i] = ids[i];
    b.pos[i] = pos[i];
    b.n_seq_id[i] = 1;
    b.seq_id[i][0] = seq[i];
    b.logits[i] = emit[i];
    if (emit[i])
      ix.push_back(i);
  }
  int rc = llama_decode(ctx, b);
  llama_batch_free(b);
  if (rc)
    return rc;
  std::vector<float *> zs(ix.size());
  for (int j = 0; j < (int)ix.size(); j++) {
    zs[j] = llama_get_logits_ith(ctx, ix[j]);
    if (!zs[j])
      return -3;
  }
  const int V = vocab();
#pragma omp parallel for num_threads(7)
  for (int j = 0; j < (int)ix.size(); j++) {
    const float *z = zs[j];
    int best = std::max_element(z, z + V) - z;
    greedy[j] = best;
    if (!measure)
      continue;
    double mx = z[best], runner = -1e100, total = 0, moment = 0;
    for (int k = 0; k < V; k++) {
      if (k != best)
        runner = std::max(runner, double(z[k]));
      double gap = mx - z[k], w = std::exp(-gap);
      total += w;
      if (w > 0)
        moment += gap * w;
    }
    features[3 * j] = (std::log(total) + moment / total) / std::log(2.);
    features[3 * j + 1] = 1. / total;
    features[3 * j + 2] = mx - runner;
  }
  return 0;
}
