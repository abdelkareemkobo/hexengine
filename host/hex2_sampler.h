#ifndef HEX2_SAMPLER_H
#define HEX2_SAMPLER_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    int id;
    float logit;
} hex2_logit_pair_t;

static inline int hex2_logit_cmp(const void *a, const void *b) {
    const hex2_logit_pair_t *x = a, *y = b;
    const int nx = isnan(x->logit), ny = isnan(y->logit);
    if (nx != ny) return nx - ny;
    if (!nx && x->logit != y->logit) return x->logit > y->logit ? -1 : 1;
    return (x->id > y->id) - (x->id < y->id);
}

typedef struct {
    float temp;            /* <= 0: greedy */
    int top_k;             /* <= 0: disabled */
    float top_p;           /* >= 1: disabled */
    float min_p;           /* <= 0: disabled */
    float repeat_penalty;  /* <= 1: disabled */
    int repeat_last_n;     /* <= 0: disabled */
    uint64_t seed;         /* 0: clock + pid */
} hex2_sampler_params_t;

#define HEX2_SAMPLER_DEFAULTS { .top_k = 40, .top_p = 0.95f, .min_p = 0.05f, \
                                .repeat_penalty = 1.0f, .repeat_last_n = 64 }

typedef struct {
    hex2_sampler_params_t p;
    uint64_t rng_s[4];
    int *ring;
    int ring_cap, ring_len, ring_pos;
} hex2_sampler_t;

int hex2_sampler_init(hex2_sampler_t *s, const hex2_sampler_params_t *p);
void hex2_sampler_free(hex2_sampler_t *s);
void hex2_sampler_accept(hex2_sampler_t *s, int id);
int hex2_sampler_needs_full_vocab(const hex2_sampler_params_t *p);

/* Supply exactly one of cands[n] or logits[n]. Returns a token id or -1 on
 * error. Inputs are unchanged. Accept the chosen token separately. */
int hex2_sampler_sample(hex2_sampler_t *s, const hex2_logit_pair_t *cands, const float *logits, int n);

/* CPU LM head. Calls using the shared worker pool are serialized by the caller. */
void hex2_sme_pack_i8(const int8_t *src, int8_t *dst, int rows, int k);
void hex2_sme_lmhead_i8(const int8_t *A, const int8_t *B, int32_t *C, int M, int K, int N, int n_threads);
int hex2_sme_lmhead_argmax(const int8_t *A, const int8_t *B, const float *scales, int32_t *C,
                           int K, int N, int n_threads, float *best_val);
void hex2_sme_prewake(uint64_t eta_ns, uint64_t margin_ns);
void hex2_sme_set_main_cpu(int cpu);

typedef struct hex2_lmsk hex2_lmsk_t;
hex2_lmsk_t *hex2_lmsk_build(const int8_t *B, const float *scales, int K, int N, int k_slice, int k_global);
void hex2_lmsk_free(hex2_lmsk_t *sk);
size_t hex2_lmsk_bytes(const hex2_lmsk_t *sk);
int hex2_lmsk_argmax(hex2_lmsk_t *sk, const float *h, const int8_t *a_raw, const float a_scale[2],
                     int n_threads, float *best_val);
/* Exact two-row INT8 scores of sketch candidates, descending, lowest id
 * first on ties. Returns at most min(max_out, k_global), or 0 on error. */
int hex2_lmsk_topk_logits(hex2_lmsk_t *sk, const float *h, const int8_t *a_raw, const float a_scale[2],
                          int n_threads, hex2_logit_pair_t *out, int max_out);

#endif
