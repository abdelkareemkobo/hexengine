#define _GNU_SOURCE
#include "hex2_spec.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ Suffix64 drafter */

int hex2_spec_suffix_propose(const hex2_spec_suffix_t *cfg, const int *history, int hist_len,
                             int *draft_out, float *draft_probs_out, int max_k) {
    if (!history || hist_len <= 0 || !draft_out || max_k <= 0) return 0;
    const int min_n  = (cfg && cfg->min_n > 0) ? cfg->min_n : HEX2_SUFFIX_MIN_N;
    const int max_n  = (cfg && cfg->max_n >= min_n) ? cfg->max_n : HEX2_SUFFIX_MAX_N;
    const int window = (cfg && cfg->window > 0) ? cfg->window : HEX2_SUFFIX_WINDOW;
    if (hist_len <= min_n) return 0;

    const int last = history[hist_len - 1];
    int min_m = hist_len - window;
    if (min_m < min_n - 1) min_m = min_n - 1;

    int best_m = -1;
    int best_len = 0;
    /* Single backwards pass: longest match wins; among equal lengths, most recent wins. */
    for (int m = hist_len - 2; m >= min_m; --m) {
        if (history[m] != last) continue;
        int lim = max_n;
        if (m + 1 < lim) lim = m + 1;
        int len = 1;
        while (len < lim && history[m - len] == history[hist_len - 1 - len]) ++len;
        if (len >= min_n && len > best_len) {
            best_len = len;
            best_m = m;
            if (best_len == max_n) break;
        }
    }
    if (best_m < 0) return 0;

    const int avail = (hist_len - 1) - best_m;
    const int k = avail < max_k ? avail : max_k;
    for (int i = 0; i < k; ++i) {
        draft_out[i] = history[best_m + 1 + i];
        if (draft_probs_out) draft_probs_out[i] = 1.0f;
    }
    return k;
}

static int suffix_vtable_propose(hex2_drafter_t *self, const int *history, int hist_len,
                                 int *draft_out, float *draft_probs_out, int max_k) {
    return hex2_spec_suffix_propose((const hex2_spec_suffix_t *)self->ctx,
                                    history, hist_len, draft_out, draft_probs_out, max_k);
}

static void suffix_vtable_on_accept(hex2_drafter_t *self, const int *emitted_toks,
                                    int n_emitted, int n_drafted, int n_accepted) {
    (void)self;
    (void)emitted_toks;
    (void)n_emitted;
    (void)n_drafted;
    (void)n_accepted;
}

static void suffix_vtable_free(hex2_drafter_t *self) {
    if (!self) return;
    free(self->ctx);
    free(self);
}

hex2_drafter_t *hex2_drafter_suffix_create(int min_n, int max_n, int window) {
    hex2_drafter_t *d = (hex2_drafter_t *)calloc(1U, sizeof(*d));
    hex2_spec_suffix_t *cfg = (hex2_spec_suffix_t *)calloc(1U, sizeof(*cfg));
    if (!d || !cfg) {
        free(d);
        free(cfg);
        return NULL;
    }
    cfg->min_n  = min_n > 0 ? min_n : HEX2_SUFFIX_MIN_N;
    cfg->max_n  = max_n >= cfg->min_n ? max_n : HEX2_SUFFIX_MAX_N;
    cfg->window = window > 0 ? window : HEX2_SUFFIX_WINDOW;
    d->name      = "suffix";
    d->propose   = suffix_vtable_propose;
    d->on_accept = suffix_vtable_on_accept;
    d->free      = suffix_vtable_free;
    d->ctx       = cfg;
    return d;
}

int hex2_spec_parse_mode(const char *s, hex2_spec_mode_t *out) {
    if (!s || !out) return -1;
    if (!*s || strcmp(s, "none") == 0) { *out = HEX2_SPEC_NONE; return 0; }
    if (strcmp(s, "suffix") == 0)      { *out = HEX2_SPEC_SUFFIX; return 0; }
    if (strcmp(s, "eagle3") == 0)      { *out = HEX2_SPEC_EAGLE3; return 0; }
    return -1;
}

const char *hex2_spec_mode_name(hex2_spec_mode_t mode) {
    if (mode == HEX2_SPEC_SUFFIX) return "suffix";
    if (mode == HEX2_SPEC_EAGLE3) return "eagle3";
    return "none";
}

/* ------------------------------------------------------------------ Lossless sampled verification */

static double spec_uniform01(uint64_t s[4]) {
    const uint64_t x = s[1] * 5ULL;
    const uint64_t result = ((x << 7) | (x >> 57)) * 9ULL;
    const uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = (s[3] << 45) | (s[3] >> 19);
    return (double)(result >> 11) * 0x1p-53;
}

static int spec_in_ring(const hex2_sampler_t *s, int id) {
    for (int i = 0; i < s->ring_len; ++i)
        if (s->ring[i] == id) return 1;
    return 0;
}

static void spec_sift_down(hex2_logit_pair_t *a, int i, int n) {
    const hex2_logit_pair_t x = a[i];
    while (i < n / 2) {
        int j = 2 * i + 1;
        if (j + 1 < n && hex2_logit_cmp(a + j, a + j + 1) < 0) ++j;
        if (hex2_logit_cmp(&x, a + j) >= 0) break;
        a[i] = a[j];
        i = j;
    }
    a[i] = x;
}

static float lookup_raw_logit(const hex2_logit_pair_t *cands, const float *dense, int n, int id) {
    if (dense) return (id >= 0 && id < n) ? dense[id] : 0.0f;
    for (int i = 0; i < n; ++i)
        if (cands[i].id == id) return cands[i].logit;
    return 0.0f;
}

/* Build normalized filtered target distribution matching hex2_sampler_sample() exactly.
 * Output entries in *out_arr[0..*out_k-1] store { id, probability } summing to 1.0. */
static int build_target_dist(const hex2_sampler_t *s,
                             const hex2_logit_pair_t *cands, const float *dense, int n,
                             hex2_logit_pair_t *local_buf, int local_cap,
                             hex2_logit_pair_t **out_arr, int *out_k) {
    if (!s || n <= 0 || (cands && dense) || (!cands && !dense)) return -1;
    const hex2_sampler_params_t *p = &s->p;
    const int k = (p->top_k > 0 && p->top_k < n) ? p->top_k : n;
    hex2_logit_pair_t *a = (k <= local_cap) ? local_buf : (hex2_logit_pair_t *)malloc((size_t)k * sizeof(*a));
    if (!a) return -1;

    unsigned char *seen = NULL;
    if (dense && s->ring_len) {
        seen = (unsigned char *)calloc((size_t)n, 1U);
        if (!seen) { if (a != local_buf) free(a); return -1; }
        for (int i = 0; i < s->ring_len; ++i)
            if ((unsigned)s->ring[i] < (unsigned)n) seen[s->ring[i]] = 1U;
    }

    for (int i = 0; i < n; ++i) {
        hex2_logit_pair_t x = cands ? cands[i] : (hex2_logit_pair_t){ i, dense[i] };
        if (isnan(x.logit)) {
            free(seen);
            if (a != local_buf) free(a);
            return -1;
        }
        if (seen ? seen[i] : spec_in_ring(s, x.id))
            x.logit = x.logit > 0.0f ? x.logit / p->repeat_penalty : x.logit * p->repeat_penalty;
        if (i < k) {
            a[i] = x;
            if (i + 1 == k && k < n)
                for (int j = k / 2 - 1; j >= 0; --j) spec_sift_down(a, j, k);
        } else if (hex2_logit_cmp(&x, a) < 0) {
            a[0] = x;
            spec_sift_down(a, 0, k);
        }
    }
    free(seen);

    qsort(a, (size_t)k, sizeof(*a), hex2_logit_cmp);
    const float mx = a[0].logit;
    if (isnan(mx)) { if (a != local_buf) free(a); return -1; }

    int m = k;
    double sum = 0.0;
    for (int i = 0; i < m; ++i) {
        const float w = (a[i].logit == mx) ? 1.0f : expf((a[i].logit - mx) / p->temp);
        if (i && w < p->min_p) { m = i; break; }
        a[i].logit = w;
        sum += (double)w;
    }
    if (p->top_p < 1.0f) {
        const double target = (double)p->top_p * sum;
        sum = 0.0;
        for (int i = 0; i < m; ++i) {
            sum += (double)a[i].logit;
            if (sum >= target) { m = i + 1; break; }
        }
    }
    const double inv = sum > 0.0 ? (1.0 / sum) : 0.0;
    for (int i = 0; i < m; ++i) a[i].logit = (float)((double)a[i].logit * inv);
    *out_arr = a;
    *out_k = m;
    return 0;
}

int hex2_spec_verify_sample(hex2_sampler_t *sampler,
                            const hex2_logit_pair_t *cands, const float *dense, int n,
                            int draft_tok, float draft_prob,
                            int *accepted, int *tok_out, float *logit_out) {
    if (!sampler || !accepted || !tok_out || !logit_out) return -1;
    hex2_logit_pair_t local[256];
    hex2_logit_pair_t *dist = NULL;
    int m = 0;
    if (build_target_dist(sampler, cands, dense, n, local, 256, &dist, &m) != 0 || m <= 0)
        return -1;

    double p_d = 0.0;
    for (int i = 0; i < m; ++i) {
        if (dist[i].id == draft_tok) { p_d = (double)dist[i].logit; break; }
    }
    const double q_d = (draft_prob > 0.0f) ? (double)draft_prob : 1.0;
    double alpha = p_d / q_d;
    if (alpha > 1.0) alpha = 1.0;

    const double u = spec_uniform01(sampler->rng_s);
    if (u < alpha) {
        *accepted = 1;
        *tok_out = draft_tok;
        *logit_out = lookup_raw_logit(cands, dense, n, draft_tok);
        if (dist != local) free(dist);
        return 0;
    }

    /* Reject: resample from normalized residual (p_target - q_draft)_+ */
    double rem_sum = 0.0;
    for (int i = 0; i < m; ++i) {
        double w = (double)dist[i].logit;
        if (dist[i].id == draft_tok) {
            w -= q_d;
            if (w < 0.0) w = 0.0;
        }
        dist[i].logit = (float)w;
        rem_sum += w;
    }

    int chosen = dist[0].id;
    if (rem_sum <= 0.0) {
        /* Numerical edge case when p_d == 1.0 within float rounding: accept draft_tok. */
        *accepted = 1;
        *tok_out = draft_tok;
        *logit_out = lookup_raw_logit(cands, dense, n, draft_tok);
        if (dist != local) free(dist);
        return 0;
    }
    double u2 = spec_uniform01(sampler->rng_s) * rem_sum;
    chosen = dist[m - 1].id;
    for (int i = 0; i < m; ++i) {
        if ((u2 -= (double)dist[i].logit) < 0.0) { chosen = dist[i].id; break; }
    }
    *accepted = 0;
    *tok_out = chosen;
    *logit_out = lookup_raw_logit(cands, dense, n, chosen);
    if (dist != local) free(dist);
    return 0;
}

int hex2_spec_sample_bonus(hex2_sampler_t *sampler,
                           const hex2_logit_pair_t *cands, const float *dense, int n,
                           int *tok_out, float *logit_out) {
    if (!sampler || !tok_out || !logit_out) return -1;
    const int tok = hex2_sampler_sample(sampler, cands, dense, n);
    if (tok < 0) return -1;
    *tok_out = tok;
    *logit_out = lookup_raw_logit(cands, dense, n, tok);
    return 0;
}

/* ------------------------------------------------------------------ Generic verify(M=1+K) loop */

static int is_stop_id(const hex2_spec_cfg_t *cfg, int tok) {
    for (int i = 0; i < cfg->n_stop; ++i)
        if (tok == cfg->stop_ids[i]) return 1;
    return 0;
}

int hex2_spec_step(hex2_drafter_t *drafter,
                   const hex2_spec_target_t *target,
                   hex2_sampler_t *sampler,
                   const hex2_spec_cfg_t *cfg,
                   const int *history, int hist_len,
                   int cur_pos, int rem_tokens,
                   hex2_spec_stats_t *stats,
                   hex2_spec_step_out_t *out) {
    if (!target || !target->forward || !sampler || !cfg || !history || hist_len <= 0 || !out)
        return -1;
    if (rem_tokens <= 0 || cur_pos + 1 >= cfg->max_seq) return -1;

    memset(out, 0, sizeof(*out));

    const int rem_seq = cfg->max_seq - cur_pos - 1;
    int max_k = cfg->spec_k;
    if (max_k > HEX2_SPEC_MAX_DRAFT) max_k = HEX2_SPEC_MAX_DRAFT;
    if (cfg->max_step_m > 0 && max_k > cfg->max_step_m - 1) max_k = cfg->max_step_m - 1;
    if (max_k > rem_tokens - 1) max_k = rem_tokens - 1;
    if (max_k > rem_seq - 1) max_k = rem_seq - 1;
    if (max_k < 0) max_k = 0;

    int draft[HEX2_SPEC_MAX_DRAFT];
    float draft_probs[HEX2_SPEC_MAX_DRAFT];
    for (int i = 0; i < HEX2_SPEC_MAX_DRAFT; ++i) draft_probs[i] = 1.0f;

    int K = 0;
    if (drafter && drafter->propose && max_k > 0) {
        K = drafter->propose(drafter, history, hist_len, draft, draft_probs, max_k);
        if (K < 0) K = 0;
        if (K > max_k) K = max_k;
        for (int i = 0; i < K; ++i) {
            if (draft[i] < 0 || draft[i] >= cfg->vocab_size) { K = i; break; }
            if (!(draft_probs[i] > 0.0f && isfinite(draft_probs[i]))) draft_probs[i] = 1.0f;
        }
    }

    int step_toks[HEX2_SPEC_MAX_DRAFT + 1];
    step_toks[0] = history[hist_len - 1];
    for (int i = 0; i < K; ++i) step_toks[1 + i] = draft[i];

    if (target->forward(target->ctx, step_toks, 1 + K, cur_pos) != 0) return -1;

    const int greedy = (sampler->p.temp <= 0.0f);
    int n_acc = 0;
    int n_emit = 0;
    hex2_spec_stop_t stop_hit = HEX2_SPEC_STOP_NONE;

    for (int i = 0; i <= K; ++i) {
        int tok = -1;
        float logit = 0.0f;
        int accepted = 0;

        if (greedy) {
            if (!target->eval_greedy ||
                target->eval_greedy(target->ctx, i, sampler, &tok, &logit) != 0)
                return -1;
            accepted = (i < K && tok == draft[i]);
        } else {
            const hex2_logit_pair_t *cands = NULL;
            const float *dense = NULL;
            int n_cands = 0;
            if (!target->eval_logits ||
                target->eval_logits(target->ctx, i, &cands, &dense, &n_cands) != 0)
                return -1;
            if (i < K) {
                if (hex2_spec_verify_sample(sampler, cands, dense, n_cands,
                                            draft[i], draft_probs[i],
                                            &accepted, &tok, &logit) != 0)
                    return -1;
            } else {
                if (hex2_spec_sample_bonus(sampler, cands, dense, n_cands, &tok, &logit) != 0)
                    return -1;
                accepted = 0;
            }
        }

        if (tok < 0 || tok >= cfg->vocab_size || !isfinite(logit)) return -1;

        if (tok == cfg->eos_id || tok == cfg->eot_id) {
            if (accepted) ++n_acc;
            stop_hit = HEX2_SPEC_STOP_EOS;
            break;
        }
        if (is_stop_id(cfg, tok)) {
            if (accepted) ++n_acc;
            stop_hit = HEX2_SPEC_STOP_ID;
            break;
        }

        out->tokens[n_emit] = tok;
        out->logits[n_emit] = logit;
        ++n_emit;
        hex2_sampler_accept(sampler, tok);
        if (accepted) ++n_acc;

        if (n_emit >= rem_tokens) {
            stop_hit = HEX2_SPEC_STOP_MAX_TOKENS;
            break;
        }
        if (cur_pos + n_emit >= cfg->max_seq - 1) {
            stop_hit = HEX2_SPEC_STOP_MAX_SEQ;
            break;
        }
        if (!accepted) break;
    }

    out->n_emitted  = n_emit;
    out->n_drafted  = K;
    out->n_accepted = n_acc;
    out->new_pos    = cur_pos + 1 + n_acc;
    out->stop_hit   = stop_hit;

    if (stats) {
        if (K > 0) {
            stats->verify_calls++;
            stats->drafted_tokens  += (uint64_t)K;
            stats->accepted_tokens += (uint64_t)n_acc;
            stats->emitted_tokens  += (uint64_t)n_emit;
        } else {
            stats->fallback_calls++;
        }
    }
    if (drafter && drafter->on_accept && n_emit > 0)
        drafter->on_accept(drafter, out->tokens, n_emit, K, n_acc);

    return 0;
}
