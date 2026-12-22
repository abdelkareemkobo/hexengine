#ifndef HEX2_SPEC_H
#define HEX2_SPEC_H

#include "hex2_sampler.h"
#include <stdint.h>

#define HEX2_SPEC_MAX_DRAFT     15
#define HEX2_SPEC_DEFAULT_K     7
#define HEX2_SUFFIX_MIN_N       2
#define HEX2_SUFFIX_MAX_N       8
#define HEX2_SUFFIX_WINDOW      4096

typedef enum {
    HEX2_SPEC_NONE   = 0,
    HEX2_SPEC_SUFFIX = 1,
    HEX2_SPEC_EAGLE3 = 2,
} hex2_spec_mode_t;

typedef enum {
    HEX2_SPEC_STOP_NONE       = 0,
    HEX2_SPEC_STOP_EOS        = 1,
    HEX2_SPEC_STOP_ID         = 2,
    HEX2_SPEC_STOP_MAX_TOKENS = 3,
    HEX2_SPEC_STOP_MAX_SEQ    = 4,
} hex2_spec_stop_t;

/* Pluggable drafter interface (Suffix64 today; EAGLE-3 / DFlash-2 plug in unchanged). */
typedef struct hex2_drafter hex2_drafter_t;

struct hex2_drafter {
    const char *name;
    /* Propose up to max_k draft continuation tokens from history[0..hist_len-1].
     * Returns K in [0, max_k]. If draft_probs_out != NULL, writes q(draft[i]) in (0, 1]. */
    int (*propose)(hex2_drafter_t *self, const int *history, int hist_len,
                   int *draft_out, float *draft_probs_out, int max_k);
    /* Notify drafter of verified outcome (optional, may be NULL). */
    void (*on_accept)(hex2_drafter_t *self, const int *emitted_toks,
                      int n_emitted, int n_drafted, int n_accepted);
    /* Destroy drafter state and self. */
    void (*free)(hex2_drafter_t *self);
    void *ctx;
};

/* Suffix64 zero-memory n-gram suffix drafter state. */
typedef struct {
    int min_n;   /* default HEX2_SUFFIX_MIN_N (2) */
    int max_n;   /* default HEX2_SUFFIX_MAX_N (8) */
    int window;  /* default HEX2_SUFFIX_WINDOW (4096) */
} hex2_spec_suffix_t;

/* Create a Suffix64 drafter (NULL on allocation failure). */
hex2_drafter_t *hex2_drafter_suffix_create(int min_n, int max_n, int window);

/* Direct Suffix64 lookup helper (useful in tests or custom loops). */
int hex2_spec_suffix_propose(const hex2_spec_suffix_t *cfg, const int *history, int hist_len,
                             int *draft_out, float *draft_probs_out, int max_k);

/* Parse spec mode string ("none", "suffix", or "eagle3"). Returns 0 on success, -1 if invalid. */
int hex2_spec_parse_mode(const char *s, hex2_spec_mode_t *out);
const char *hex2_spec_mode_name(hex2_spec_mode_t mode);

/* Target model callbacks for generic verify(M = 1 + K) execution. */
typedef struct {
    void *ctx;
    /* Execute target model forward pass on toks[0..m-1] at KV positions [pos0..pos0+m-1]. */
    int (*forward)(void *ctx, const int *toks, int m, int pos0);
    /* Greedy evaluation of row (0 <= row < m); writes unmodified logit to *logit_out. */
    int (*eval_greedy)(void *ctx, int row, hex2_sampler_t *sampler, int *tok_out, float *logit_out);
    /* Candidate or full logits of row (0 <= row < m) for sampled (temp > 0) verification.
     * Sets exactly one of *cands_out or *dense_out to non-NULL and writes count to *n_out. */
    int (*eval_logits)(void *ctx, int row, const hex2_logit_pair_t **cands_out,
                       const float **dense_out, int *n_out);
} hex2_spec_target_t;

typedef struct {
    uint64_t verify_calls;    /* multi-token verify steps (K >= 1) */
    uint64_t fallback_calls;  /* M=1 fallback steps (K == 0) */
    uint64_t drafted_tokens;  /* sum of K across verify steps */
    uint64_t accepted_tokens; /* sum of accepted draft tokens */
    uint64_t emitted_tokens;  /* sum of tokens emitted during verify steps */
} hex2_spec_stats_t;

typedef struct {
    int eos_id;
    int eot_id;
    const int *stop_ids;
    int n_stop;
    int vocab_size;
    int max_seq;
    int spec_k;       /* requested max draft tokens per step (1..HEX2_SPEC_MAX_DRAFT) */
    int max_step_m;   /* max M allowed by backend for this step (>= 1) */
} hex2_spec_cfg_t;

typedef struct {
    int tokens[HEX2_SPEC_MAX_DRAFT + 1];
    float logits[HEX2_SPEC_MAX_DRAFT + 1];
    int n_emitted;
    int n_drafted;
    int n_accepted;
    int new_pos;
    hex2_spec_stop_t stop_hit;
} hex2_spec_step_out_t;

/* Lossless rejection sampling verification of one draft token against filtered target logits.
 * Supply exactly one of cands[n] or dense[n]. Uses sampler's RNG and filter params.
 * Sets *accepted (1 if draft_tok accepted, 0 if rejected/resampled), *tok_out, and unmodified *logit_out. */
int hex2_spec_verify_sample(hex2_sampler_t *sampler,
                            const hex2_logit_pair_t *cands, const float *dense, int n,
                            int draft_tok, float draft_prob,
                            int *accepted, int *tok_out, float *logit_out);

/* Sample bonus token from filtered target logits (unmodified logit in *logit_out). */
int hex2_spec_sample_bonus(hex2_sampler_t *sampler,
                           const hex2_logit_pair_t *cands, const float *dense, int n,
                           int *tok_out, float *logit_out);

/* Execute one verify(M = 1 + K) step starting with history[hist_len - 1] at KV position cur_pos.
 * rem_tokens >= 1 is remaining generation budget (max_tokens - generated).
 * Updates sampler via hex2_sampler_accept() for every emitted token, and updates *stats if non-NULL.
 * Returns 0 on success, -1 on error. */
int hex2_spec_step(hex2_drafter_t *drafter,
                   const hex2_spec_target_t *target,
                   hex2_sampler_t *sampler,
                   const hex2_spec_cfg_t *cfg,
                   const int *history, int hist_len,
                   int cur_pos, int rem_tokens,
                   hex2_spec_stats_t *stats,
                   hex2_spec_step_out_t *out);

#endif /* HEX2_SPEC_H */
