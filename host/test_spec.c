/* Standalone CPU unit tests for Suffix64, verify(M=K) speculative decoding, and thermal surfing.
 * Zero DSP / FastRPC / model dependencies. */
#define _GNU_SOURCE
#include "hex2_spec.h"
#include "hex2_thermal.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* ------------------------------------------------------------------ 1. Suffix64 tests */

static void test_suffix64(void) {
    hex2_spec_mode_t mode = HEX2_SPEC_NONE;
    assert(hex2_spec_parse_mode("none", &mode) == 0 && mode == HEX2_SPEC_NONE);
    assert(hex2_spec_parse_mode("suffix", &mode) == 0 && mode == HEX2_SPEC_SUFFIX);
    assert(hex2_spec_parse_mode("eagle", &mode) == -1);
    assert(strcmp(hex2_spec_mode_name(HEX2_SPEC_NONE), "none") == 0);
    assert(strcmp(hex2_spec_mode_name(HEX2_SPEC_SUFFIX), "suffix") == 0);

    hex2_drafter_t *d = hex2_drafter_suffix_create(2, 8, 4096);
    assert(d != NULL && strcmp(d->name, "suffix") == 0);

    int draft[16];
    float probs[16];

    /* Boundary lengths: empty, 1, 2 -> no match */
    const int tiny[] = { 10, 20 };
    assert(d->propose(d, NULL, 0, draft, probs, 7) == 0);
    assert(d->propose(d, tiny, 1, draft, probs, 7) == 0);
    assert(d->propose(d, tiny, 2, draft, probs, 7) == 0);

    /* Minimal match of length 2 with 1 token continuation: [5, 5, 5] */
    const int rep3[] = { 5, 5, 5 };
    assert(d->propose(d, rep3, 3, draft, probs, 7) == 1);
    assert(draft[0] == 5 && probs[0] == 1.0f);

    /* No match */
    const int uniq[] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    assert(d->propose(d, uniq, 8, draft, probs, 7) == 0);

    /* Code-like repetition: full K=7 continuation */
    const int code[] = {
        100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
        200, 201, 202,
        100, 101, 102, 103
    };
    int k = d->propose(d, code, (int)(sizeof(code) / sizeof(code[0])), draft, probs, 7);
    assert(k == 7);
    for (int i = 0; i < 7; ++i) {
        assert(draft[i] == 104 + i);
        assert(probs[i] == 1.0f);
    }

    /* Longest match wins over shorter more-recent match:
     * Earlier 4-gram [9,1,2,3] -> continues with 40,41
     * Recent  3-gram [1,2,3]   -> continues with 50,51 */
    const int longer[] = { 9, 1, 2, 3, 40, 41, 77, 1, 2, 3, 50, 51, 9, 1, 2, 3 };
    k = d->propose(d, longer, (int)(sizeof(longer) / sizeof(longer[0])), draft, probs, 4);
    assert(k == 4 && draft[0] == 40 && draft[1] == 41 && draft[2] == 77 && draft[3] == 1);

    /* Equal-length tiebreak: most recent match wins */
    const int recent[] = { 1, 2, 3, 40, 41, 99, 1, 2, 3, 50, 51, 88, 1, 2, 3 };
    k = d->propose(d, recent, (int)(sizeof(recent) / sizeof(recent[0])), draft, probs, 3);
    assert(k == 3 && draft[0] == 50 && draft[1] == 51 && draft[2] == 88);

    /* Partial continuation (avail < max_k) */
    const int partial[] = { 10, 20, 30, 10, 20 };
    k = d->propose(d, partial, 5, draft, probs, 7);
    assert(k == 3 && draft[0] == 30 && draft[1] == 10 && draft[2] == 20);

    /* Window cap (4096): match outside window is ignored; match inside window is found */
    const int big_len = 4200;
    int *big = (int *)malloc((size_t)big_len * sizeof(int));
    assert(big != NULL);
    for (int i = 0; i < big_len; ++i) big[i] = 10000 + i;
    /* Place pattern [7, 8, 9] -> 777 at index 10 (outside 4096 window) */
    big[10] = 7; big[11] = 8; big[12] = 9; big[13] = 777;
    big[big_len - 3] = 7; big[big_len - 2] = 8; big[big_len - 1] = 9;
    assert(d->propose(d, big, big_len, draft, probs, 4) == 0);
    /* Place pattern inside window at index 500 */
    big[500] = 7; big[501] = 8; big[502] = 9; big[503] = 888;
    k = d->propose(d, big, big_len, draft, probs, 4);
    assert(k == 4 && draft[0] == 888);
    free(big);

    d->on_accept(d, draft, 1, 4, 1);
    d->free(d);
    puts("PASS suffix64: longest match, recency tiebreak, partial, window cap, boundaries");
}

/* ------------------------------------------------------------------ 2. Mock model & verify(M=K) */

#define MOCK_VOCAB 64
#define MOCK_MAX_SEQ 256
#define MOCK_EOS 63
#define MOCK_STOP 62

typedef struct {
    int kv[MOCK_MAX_SEQ];
    int last_m;
    int last_pos0;
    float row_logits[HEX2_SPEC_MAX_DRAFT + 1][MOCK_VOCAB];
    /* Mode 0: rolling hash of KV[0..pos] (detects ANY KV rollback bug!).
     * Mode 1: scripted deterministic target sequence (after prompt) for EOS / accept tests. */
    int mode;
    const int *script;
    int script_len;
    int prompt_len;
    int forward_calls;
} mock_model_t;

static int mock_next_tok_for_prefix(const mock_model_t *m, int pos) {
    if (m->mode == 1) {
        const int idx = pos - (m->prompt_len - 1);
        if (idx >= 0 && idx < m->script_len) return m->script[idx];
        return MOCK_EOS;
    }
    /* Deterministic periodic-yet-prefix-dependent sequence: mixes KV prefix hash with
     * structured repetition so Suffix64 gets real hits while ANY stale KV poisons the hash. */
    uint32_t h = 2166136261U;
    for (int i = 0; i <= pos; ++i) {
        h ^= (uint32_t)(m->kv[i] + 17);
        h *= 16777619U;
    }
    if (pos >= 6 && m->kv[pos] == 12 && m->kv[pos - 1] == 11) return 13;
    if (pos >= 6 && m->kv[pos] == 13 && m->kv[pos - 1] == 12) return 14;
    if (pos >= 6 && m->kv[pos] == 14 && m->kv[pos - 1] == 13) return 15;
    if (pos >= 6 && m->kv[pos] == 15 && m->kv[pos - 1] == 14) return 11;
    if (pos >= 6 && m->kv[pos] == 11 && m->kv[pos - 1] == 15) return 12;
    return (int)(h % 50U);
}

static int mock_forward(void *vctx, const int *toks, int m, int pos0) {
    mock_model_t *mod = (mock_model_t *)vctx;
    assert(m >= 1 && m <= HEX2_SPEC_MAX_DRAFT + 1);
    assert(pos0 >= 0 && pos0 + m <= MOCK_MAX_SEQ);
    mod->forward_calls++;
    mod->last_m = m;
    mod->last_pos0 = pos0;
    for (int r = 0; r < m; ++r) mod->kv[pos0 + r] = toks[r];
    for (int r = 0; r < m; ++r) {
        const int target = mock_next_tok_for_prefix(mod, pos0 + r);
        for (int v = 0; v < MOCK_VOCAB; ++v)
            mod->row_logits[r][v] = (v == target) ? 10.0f : (float)(v % 7) * 0.1f;
    }
    return 0;
}

static int mock_eval_greedy(void *vctx, int row, hex2_sampler_t *sampler, int *tok_out, float *logit_out) {
    mock_model_t *mod = (mock_model_t *)vctx;
    assert(row >= 0 && row < mod->last_m);
    const float *lg = mod->row_logits[row];
    const int tok = hex2_sampler_sample(sampler, NULL, lg, MOCK_VOCAB);
    assert(tok >= 0 && tok < MOCK_VOCAB);
    *tok_out = tok;
    *logit_out = lg[tok];
    return 0;
}

static int mock_eval_logits(void *vctx, int row, const hex2_logit_pair_t **cands_out,
                            const float **dense_out, int *n_out) {
    mock_model_t *mod = (mock_model_t *)vctx;
    assert(row >= 0 && row < mod->last_m);
    *cands_out = NULL;
    *dense_out = mod->row_logits[row];
    *n_out = MOCK_VOCAB;
    return 0;
}

/* Custom controllable drafter for testing 0-accept, partial-accept, full K+1 accept, and mid-draft EOS. */
typedef struct {
    int seq[HEX2_SPEC_MAX_DRAFT];
    int len;
} fixed_drafter_ctx_t;

static int fixed_propose(hex2_drafter_t *self, const int *history, int hist_len,
                         int *draft_out, float *draft_probs_out, int max_k) {
    (void)history; (void)hist_len;
    const fixed_drafter_ctx_t *c = (const fixed_drafter_ctx_t *)self->ctx;
    int k = c->len < max_k ? c->len : max_k;
    for (int i = 0; i < k; ++i) {
        draft_out[i] = c->seq[i];
        if (draft_probs_out) draft_probs_out[i] = 1.0f;
    }
    return k;
}

/* Reference sequential M=1 greedy decode on mock_model_t. */
static int run_m1_reference(mock_model_t *mod, const int *prompt, int n_prompt,
                            const hex2_sampler_params_t *sp, int max_tokens, int max_seq,
                            const int *stop_ids, int n_stop,
                            int *out_toks, hex2_spec_stop_t *out_reason) {
    hex2_sampler_t s;
    assert(hex2_sampler_init(&s, sp) == 0);
    for (int i = 0; i < n_prompt; ++i) hex2_sampler_accept(&s, prompt[i]);
    for (int i = 0; i < n_prompt; ++i) mod->kv[i] = prompt[i];
    /* Prefill last row */
    assert(mock_forward(mod, prompt + n_prompt - 1, 1, n_prompt - 1) == 0);
    int cur_pos = n_prompt;
    int gen = 0;
    *out_reason = HEX2_SPEC_STOP_MAX_TOKENS;
    while (gen < max_tokens) {
        int tok = -1;
        float logit = 0.0f;
        assert(mock_eval_greedy(mod, 0, &s, &tok, &logit) == 0);
        if (tok == MOCK_EOS) { *out_reason = HEX2_SPEC_STOP_EOS; break; }
        int hit_stop = 0;
        for (int i = 0; i < n_stop; ++i) if (tok == stop_ids[i]) hit_stop = 1;
        if (hit_stop) { *out_reason = HEX2_SPEC_STOP_ID; break; }
        hex2_sampler_accept(&s, tok);
        out_toks[gen++] = tok;
        if (gen == max_tokens) { *out_reason = HEX2_SPEC_STOP_MAX_TOKENS; break; }
        if (cur_pos + 1 >= max_seq) { *out_reason = HEX2_SPEC_STOP_MAX_SEQ; break; }
        assert(mock_forward(mod, &tok, 1, cur_pos) == 0);
        ++cur_pos;
    }
    hex2_sampler_free(&s);
    return gen;
}

/* Speculative decode driver matching host/hex2_main.c's generate() loop. */
static int run_spec_decode(mock_model_t *mod, hex2_drafter_t *drafter,
                           const int *prompt, int n_prompt,
                           const hex2_sampler_params_t *sp, int max_tokens, int max_seq,
                           int spec_k, const int *stop_ids, int n_stop,
                           int *out_toks, hex2_spec_stop_t *out_reason, hex2_spec_stats_t *stats) {
    hex2_sampler_t s;
    assert(hex2_sampler_init(&s, sp) == 0);
    int history[MOCK_MAX_SEQ];
    for (int i = 0; i < n_prompt; ++i) {
        hex2_sampler_accept(&s, prompt[i]);
        history[i] = prompt[i];
        mod->kv[i] = prompt[i];
    }
    int hist_len = n_prompt;
    assert(mock_forward(mod, prompt + n_prompt - 1, 1, n_prompt - 1) == 0);
    int cur_pos = n_prompt;
    int gen = 0;
    *out_reason = HEX2_SPEC_STOP_MAX_TOKENS;
    memset(stats, 0, sizeof(*stats));

    if (gen < max_tokens) {
        int tok = -1;
        float logit = 0.0f;
        assert(mock_eval_greedy(mod, 0, &s, &tok, &logit) == 0);
        if (tok == MOCK_EOS) { *out_reason = HEX2_SPEC_STOP_EOS; goto done; }
        for (int i = 0; i < n_stop; ++i) if (tok == stop_ids[i]) { *out_reason = HEX2_SPEC_STOP_ID; goto done; }
        hex2_sampler_accept(&s, tok);
        history[hist_len++] = tok;
        out_toks[gen++] = tok;
        if (gen == max_tokens) { *out_reason = HEX2_SPEC_STOP_MAX_TOKENS; goto done; }
        if (cur_pos + 1 >= max_seq) { *out_reason = HEX2_SPEC_STOP_MAX_SEQ; goto done; }
    }

    const hex2_spec_target_t target = {
        .ctx = mod, .forward = mock_forward, .eval_greedy = mock_eval_greedy, .eval_logits = mock_eval_logits,
    };
    const hex2_spec_cfg_t cfg = {
        .eos_id = MOCK_EOS, .eot_id = -1, .stop_ids = stop_ids, .n_stop = n_stop,
        .vocab_size = MOCK_VOCAB, .max_seq = max_seq, .spec_k = spec_k, .max_step_m = 16,
    };
    while (gen < max_tokens && cur_pos + 1 < max_seq) {
        hex2_spec_step_out_t sout;
        assert(hex2_spec_step(drafter, &target, &s, &cfg, history, hist_len,
                              cur_pos, max_tokens - gen, stats, &sout) == 0);
        for (int j = 0; j < sout.n_emitted; ++j) {
            out_toks[gen++] = sout.tokens[j];
            if (hist_len < MOCK_MAX_SEQ) history[hist_len++] = sout.tokens[j];
        }
        cur_pos = sout.new_pos;
        if (sout.stop_hit != HEX2_SPEC_STOP_NONE) { *out_reason = sout.stop_hit; break; }
    }
done:
    hex2_sampler_free(&s);
    return gen;
}

static void test_verify_greedy_cases(void) {
    const int prompt[] = { 1, 2, 3, 4 };
    const int script[] = { 10, 20, 30, 40, 50, 60, 11, 12, MOCK_EOS, 13, 14 };
    const hex2_sampler_params_t greedy_p = { .temp = 0.0f, .repeat_penalty = 1.0f, .repeat_last_n = 0 };

    /* 1. 0 accepted (wrong draft): verify emits 1 corrected token & rolls back KV */
    {
        mock_model_t m_ref = { .mode = 1, .script = script, .script_len = 11, .prompt_len = 4 };
        mock_model_t m_sp  = m_ref;
        fixed_drafter_ctx_t fc = { .seq = { 9, 9, 9, 9 }, .len = 4 };
        hex2_drafter_t fd = { .name = "wrong", .propose = fixed_propose, .ctx = &fc };
        int ref[32], sp[32];
        hex2_spec_stop_t r_ref, r_sp;
        hex2_spec_stats_t st;
        int n_ref = run_m1_reference(&m_ref, prompt, 4, &greedy_p, 6, 64, NULL, 0, ref, &r_ref);
        int n_sp  = run_spec_decode(&m_sp, &fd, prompt, 4, &greedy_p, 6, 64, 4, NULL, 0, sp, &r_sp, &st);
        assert(n_ref == 6 && n_sp == 6 && r_ref == r_sp);
        assert(memcmp(ref, sp, 6 * sizeof(int)) == 0);
        assert(st.accepted_tokens == 0 && st.verify_calls == 4 && st.fallback_calls == 1);
    }

    /* 2. Partial accept (first 2 match, 3rd wrong): emits 3 tokens in 1 verify step */
    {
        mock_model_t m_sp = { .mode = 1, .script = script, .script_len = 11, .prompt_len = 4 };
        fixed_drafter_ctx_t fc = { .seq = { 20, 30, 9, 9 }, .len = 4 };
        hex2_drafter_t fd = { .name = "partial", .propose = fixed_propose, .ctx = &fc };
        hex2_sampler_t s;
        assert(hex2_sampler_init(&s, &greedy_p) == 0);
        for (int i = 0; i < 4; ++i) m_sp.kv[i] = prompt[i];
        const int history[] = { 1, 2, 3, 4, 10 };
        const hex2_spec_target_t target = {
            .ctx = &m_sp, .forward = mock_forward, .eval_greedy = mock_eval_greedy, .eval_logits = mock_eval_logits,
        };
        const hex2_spec_cfg_t cfg = {
            .eos_id = MOCK_EOS, .eot_id = -1, .vocab_size = MOCK_VOCAB,
            .max_seq = 64, .spec_k = 4, .max_step_m = 16,
        };
        hex2_spec_stats_t st = {0};
        hex2_spec_step_out_t sout;
        assert(hex2_spec_step(&fd, &target, &s, &cfg, history, 5, 4, 10, &st, &sout) == 0);
        assert(sout.n_drafted == 4 && sout.n_accepted == 2 && sout.n_emitted == 3);
        assert(sout.tokens[0] == 20 && sout.tokens[1] == 30 && sout.tokens[2] == 40);
        assert(sout.new_pos == 7 && sout.stop_hit == HEX2_SPEC_STOP_NONE);
        assert(st.verify_calls == 1 && st.drafted_tokens == 4 && st.accepted_tokens == 2 && st.emitted_tokens == 3);
        hex2_sampler_free(&s);
    }

    /* 3. Full K+1 accept (all 4 draft tokens accepted + bonus token = 5 tokens in 1 verify step!) */
    {
        mock_model_t m_sp = { .mode = 1, .script = script, .script_len = 11, .prompt_len = 4 };
        fixed_drafter_ctx_t fc = { .seq = { 20, 30, 40, 50 }, .len = 4 };
        hex2_drafter_t fd = { .name = "full", .propose = fixed_propose, .ctx = &fc };
        int sp[32];
        hex2_spec_stop_t r_sp;
        hex2_spec_stats_t st;
        int n_sp = run_spec_decode(&m_sp, &fd, prompt, 4, &greedy_p, 6, 64, 4, NULL, 0, sp, &r_sp, &st);
        assert(n_sp == 6 && r_sp == HEX2_SPEC_STOP_MAX_TOKENS);
        assert(sp[0] == 10 && sp[1] == 20 && sp[2] == 30 && sp[3] == 40 && sp[4] == 50 && sp[5] == 60);
        assert(st.verify_calls == 1 && st.drafted_tokens == 4 && st.accepted_tokens == 4 && st.emitted_tokens == 5);
    }

    /* 4. EOS mid-draft: draft includes EOS and tokens past EOS -> stops cleanly without emitting past EOS */
    {
        const int eos_script[] = { 10, 20, 30, MOCK_EOS, 40, 50 };
        mock_model_t m_ref = { .mode = 1, .script = eos_script, .script_len = 6, .prompt_len = 4 };
        mock_model_t m_sp  = m_ref;
        fixed_drafter_ctx_t fc = { .seq = { 20, 30, MOCK_EOS, 40, 50 }, .len = 5 };
        hex2_drafter_t fd = { .name = "eos-mid", .propose = fixed_propose, .ctx = &fc };
        int ref[32], sp[32];
        hex2_spec_stop_t r_ref, r_sp;
        hex2_spec_stats_t st;
        int n_ref = run_m1_reference(&m_ref, prompt, 4, &greedy_p, 16, 64, NULL, 0, ref, &r_ref);
        int n_sp  = run_spec_decode(&m_sp, &fd, prompt, 4, &greedy_p, 16, 64, 5, NULL, 0, sp, &r_sp, &st);
        assert(n_ref == 3 && n_sp == 3 && r_ref == HEX2_SPEC_STOP_EOS && r_sp == HEX2_SPEC_STOP_EOS);
        assert(sp[0] == 10 && sp[1] == 20 && sp[2] == 30);
        assert(st.verify_calls == 1 && st.emitted_tokens == 2);
    }

    /* 5. stop_ids mid-draft */
    {
        const int stop_script[] = { 10, 20, MOCK_STOP, 30 };
        const int stops[] = { MOCK_STOP };
        mock_model_t m_ref = { .mode = 1, .script = stop_script, .script_len = 4, .prompt_len = 4 };
        mock_model_t m_sp  = m_ref;
        fixed_drafter_ctx_t fc = { .seq = { 20, MOCK_STOP, 30 }, .len = 3 };
        hex2_drafter_t fd = { .name = "stop-mid", .propose = fixed_propose, .ctx = &fc };
        int ref[32], sp[32];
        hex2_spec_stop_t r_ref, r_sp;
        hex2_spec_stats_t st;
        int n_ref = run_m1_reference(&m_ref, prompt, 4, &greedy_p, 16, 64, stops, 1, ref, &r_ref);
        int n_sp  = run_spec_decode(&m_sp, &fd, prompt, 4, &greedy_p, 16, 64, 3, stops, 1, sp, &r_sp, &st);
        assert(n_ref == 2 && n_sp == 2 && r_ref == HEX2_SPEC_STOP_ID && r_sp == HEX2_SPEC_STOP_ID);
        assert(memcmp(ref, sp, 2 * sizeof(int)) == 0);
    }

    /* 6. max_tokens and max_seq boundaries across every size 1..12 */
    for (int max_tok = 1; max_tok <= 12; ++max_tok) {
        for (int max_seq = 5; max_seq <= 14; ++max_seq) {
            mock_model_t m_ref = { .mode = 0, .prompt_len = 4 };
            mock_model_t m_sp  = m_ref;
            hex2_drafter_t *sd = hex2_drafter_suffix_create(2, 8, 4096);
            int ref[32], sp[32];
            hex2_spec_stop_t r_ref, r_sp;
            hex2_spec_stats_t st;
            const int p_rep[] = { 11, 12, 13, 14, 15, 11, 12 };
            const int np = (max_seq > 8) ? 7 : 4;
            int n_ref = run_m1_reference(&m_ref, p_rep, np, &greedy_p, max_tok, max_seq, NULL, 0, ref, &r_ref);
            int n_sp  = run_spec_decode(&m_sp, sd, p_rep, np, &greedy_p, max_tok, max_seq, 7, NULL, 0, sp, &r_sp, &st);
            assert(n_ref == n_sp && r_ref == r_sp);
            if (n_ref > 0) assert(memcmp(ref, sp, (size_t)n_ref * sizeof(int)) == 0);
            sd->free(sd);
        }
    }

    /* 7. End-to-end Suffix64 on prefix-hash mock model (validates KV rollback + repeat_penalty!) */
    {
        const int p_code[] = { 11, 12, 13, 14, 15, 11, 12, 13 };
        hex2_sampler_params_t rp = { .temp = 0.0f, .repeat_penalty = 1.0f, .repeat_last_n = 0 };
        mock_model_t m_ref = { .mode = 0, .prompt_len = 8 };
        mock_model_t m_sp  = m_ref;
        hex2_drafter_t *sd = hex2_drafter_suffix_create(2, 8, 4096);
        int ref[100], sp[100];
        hex2_spec_stop_t r_ref, r_sp;
        hex2_spec_stats_t st;
        int n_ref = run_m1_reference(&m_ref, p_code, 8, &rp, 60, 200, NULL, 0, ref, &r_ref);
        int n_sp  = run_spec_decode(&m_sp, sd, p_code, 8, &rp, 60, 200, 7, NULL, 0, sp, &r_sp, &st);
        assert(n_ref == 60 && n_sp == 60 && r_ref == r_sp);
        assert(memcmp(ref, sp, 60 * sizeof(int)) == 0);
        assert(st.verify_calls > 0 && st.accepted_tokens > 40);
        assert(m_sp.forward_calls < m_ref.forward_calls / 3);
        printf("PASS verify(M=K) greedy + Suffix64: 60/60 exact match, %llu/%llu accepted (%.2f tok/step, %d vs %d fwd calls)\n",
               (unsigned long long)st.accepted_tokens, (unsigned long long)st.drafted_tokens,
               (double)st.emitted_tokens / (double)st.verify_calls, m_sp.forward_calls, m_ref.forward_calls);
        sd->free(sd);

        /* Also test with repeat_penalty > 1.0 (every KV rollback + sampler ring must match M=1!) */
        rp.repeat_penalty = 1.35f;
        rp.repeat_last_n = 8;
        m_ref = (mock_model_t){ .mode = 0, .prompt_len = 8 };
        m_sp  = m_ref;
        sd = hex2_drafter_suffix_create(2, 8, 4096);
        n_ref = run_m1_reference(&m_ref, p_code, 8, &rp, 40, 200, NULL, 0, ref, &r_ref);
        n_sp  = run_spec_decode(&m_sp, sd, p_code, 8, &rp, 40, 200, 5, NULL, 0, sp, &r_sp, &st);
        assert(n_ref == 40 && n_sp == 40 && r_ref == r_sp);
        assert(memcmp(ref, sp, 40 * sizeof(int)) == 0);
        sd->free(sd);
    }

    puts("PASS verify(M=K): 0-accept, partial, full K+1, mid-draft EOS/stop, max_tokens/max_seq, KV rollback, repeat_penalty");
}

/* ------------------------------------------------------------------ 3. Lossless sampled verification */

static void test_verify_sampled_lossless(void) {
    /* Exact target probabilities: [0.60, 0.30, 0.10] -> logits = log(p) */
    const float logits[4] = { logf(0.60f), logf(0.30f), logf(0.10f), -100.0f };
    const hex2_logit_pair_t cands[3] = {
        { 0, logits[0] }, { 1, logits[1] }, { 2, logits[2] }
    };
    const hex2_sampler_params_t sp = { .temp = 1.0f, .top_k = 0, .top_p = 1.0f, .min_p = 0.0f, .seed = 42 };
    hex2_sampler_t s;
    assert(hex2_sampler_init(&s, &sp) == 0);

    const int N = 40000;
    /* Case A: draft token 0 (p=0.60) on dense logits */
    int counts[4] = {0}, acc_cnt = 0;
    for (int i = 0; i < N; ++i) {
        int acc = 0, tok = -1;
        float lg = 0.0f;
        assert(hex2_spec_verify_sample(&s, NULL, logits, 4, 0, 1.0f, &acc, &tok, &lg) == 0);
        assert(tok >= 0 && tok < 3);
        assert(fabsf(lg - logits[tok]) < 1e-6f);
        counts[tok]++;
        acc_cnt += acc;
    }
    assert(fabs((double)counts[0] / N - 0.60) < 0.015);
    assert(fabs((double)counts[1] / N - 0.30) < 0.015);
    assert(fabs((double)counts[2] / N - 0.10) < 0.015);
    assert(fabs((double)acc_cnt / N - 0.60) < 0.015);

    /* Case B: draft token 99 (outside sparse top-k support, p_d = 0.0) on sparse cands */
    memset(counts, 0, sizeof(counts));
    acc_cnt = 0;
    for (int i = 0; i < N; ++i) {
        int acc = 0, tok = -1;
        float lg = 0.0f;
        assert(hex2_spec_verify_sample(&s, cands, NULL, 3, 99, 1.0f, &acc, &tok, &lg) == 0);
        assert(acc == 0 && tok >= 0 && tok < 3);
        counts[tok]++;
    }
    assert(fabs((double)counts[0] / N - 0.60) < 0.015);
    assert(fabs((double)counts[1] / N - 0.30) < 0.015);
    assert(fabs((double)counts[2] / N - 0.10) < 0.015);

    /* Case C: deterministic single-support token (p_d == 1.0) always accepts without div-by-zero */
    const float one_hot[2] = { 50.0f, -50.0f };
    for (int i = 0; i < 64; ++i) {
        int acc = 0, tok = -1;
        float lg = 0.0f;
        assert(hex2_spec_verify_sample(&s, NULL, one_hot, 2, 0, 1.0f, &acc, &tok, &lg) == 0);
        assert(acc == 1 && tok == 0 && lg == 50.0f);
    }

    /* Case D: NaN rejection */
    const float bad[2] = { NAN, 1.0f };
    int acc = 0, tok = -1;
    float lg = 0.0f;
    assert(hex2_spec_verify_sample(&s, NULL, bad, 2, 0, 1.0f, &acc, &tok, &lg) == -1);

    hex2_sampler_free(&s);
    puts("PASS verify(M=K) lossless sampled rejection: dense + sparse distributions match target within 1.5%");
}

/* ------------------------------------------------------------------ 4. Thermal-surfing tests */

static void write_str_file(const char *path, const char *content) {
    FILE *f = fopen(path, "w");
    assert(f != NULL);
    fputs(content, f);
    fclose(f);
}

static void test_thermal(void) {
    uint32_t ms = 999, cap = 999;

    /* Policy evaluation across cool, soft surf, and hard guard thresholds */
    assert(hex2_thermal_surf_eval(50, 45, 40, &ms, &cap) == HEX2_THERM_COOL && ms == 0 && cap == 0);
    assert(hex2_thermal_surf_eval(77, 69, 80, &ms, &cap) == HEX2_THERM_COOL && ms == 0 && cap == 0);

    assert(hex2_thermal_surf_eval(78, 50, 40, &ms, &cap) == HEX2_THERM_SURF && ms == 50 && cap == 6);
    assert(hex2_thermal_surf_eval(79, 50, 40, &ms, &cap) == HEX2_THERM_SURF && ms == 100 && cap == 6);
    assert(hex2_thermal_surf_eval(80, 50, 40, &ms, &cap) == HEX2_THERM_SURF && ms == 150 && cap == 4);
    assert(hex2_thermal_surf_eval(81, 50, 40, &ms, &cap) == HEX2_THERM_SURF && ms == 200 && cap == 4);
    assert(hex2_thermal_surf_eval(82, 50, 40, &ms, &cap) == HEX2_THERM_SURF && ms == 250 && cap == 4);

    assert(hex2_thermal_surf_eval(60, 70, 40, &ms, &cap) == HEX2_THERM_SURF && ms == 50 && cap == 6);
    assert(hex2_thermal_surf_eval(60, 71, 40, &ms, &cap) == HEX2_THERM_SURF && ms == 100 && cap == 6);
    assert(hex2_thermal_surf_eval(60, 72, 40, &ms, &cap) == HEX2_THERM_SURF && ms == 150 && cap == 4);

    assert(hex2_thermal_surf_eval(83, 50, 40, &ms, &cap) == HEX2_THERM_GUARD && ms == 200 && cap == 4);
    assert(hex2_thermal_surf_eval(50, 73, 40, &ms, &cap) == HEX2_THERM_GUARD && ms == 200 && cap == 4);

    /* Synthetic sysfs directory test (verifies cached fd polling without re-walking dir) */
    char tmpl[] = "/tmp/hex2_therm_XXXXXX";
    char *dir = mkdtemp(tmpl);
    assert(dir != NULL);
    char p[512];
    const char *znames[5] = { "thermal_zone0", "thermal_zone1", "thermal_zone2", "thermal_zone3", "thermal_zone4" };
    const char *types[5]  = { "cpu-0-0-0-thermal\n", "cpu-1-0-0-thermal\n", "nsphmx-0-thermal\n",
                              "gpuss-0-thermal\n", "qcom-battmgr-bat\n" };
    const char *vals[5]   = { "52300\n", "64800\n", "58100\n", "49900\n", "99000\n" };
    for (int i = 0; i < 5; ++i) {
        snprintf(p, sizeof(p), "%s/%s", dir, znames[i]);
        assert(mkdir(p, 0700) == 0);
        snprintf(p, sizeof(p), "%s/%s/type", dir, znames[i]);
        write_str_file(p, types[i]);
        snprintf(p, sizeof(p), "%s/%s/temp", dir, znames[i]);
        write_str_file(p, vals[i]);
    }

    unsetenv("HEX2_THERMAL_SURF");
    hex2_thermal_t t;
    hex2_thermal_init_dir(&t, dir);
    assert(t.surf_enabled == 1 && t.n_zones == 4); /* battmgr excluded */
    assert(hex2_thermal_poll(&t) == 0);
    assert(t.cpu_c == 64 && t.npu_c == 58 && t.gpu_c == 49);
    assert(hex2_thermal_surf_check(&t, &ms, &cap) == HEX2_THERM_COOL && ms == 0 && cap == 0);

    /* Update temp file in place -> cached fd picks up new value */
    snprintf(p, sizeof(p), "%s/thermal_zone2/temp", dir);
    write_str_file(p, "69500\n");
    assert(hex2_thermal_poll(&t) == 0);
    assert(t.npu_c == 69);

    /* Opt-out via HEX2_THERMAL_SURF=0 skips soft surf sleep even at 78 C */
    setenv("HEX2_THERMAL_SURF", "0", 1);
    hex2_thermal_close(&t);
    hex2_thermal_init_dir(&t, dir);
    assert(t.surf_enabled == 0);
    snprintf(p, sizeof(p), "%s/thermal_zone1/temp", dir);
    write_str_file(p, "79000\n");
    assert(hex2_thermal_surf_check(&t, &ms, &cap) == HEX2_THERM_SURF && ms == 0 && cap == 0);
    assert(t.surf_events == 0 && t.total_backoff_ms == 0);
    hex2_thermal_close(&t);
    unsetenv("HEX2_THERMAL_SURF");

    /* Clean up synthetic temp directory */
    for (int i = 0; i < 5; ++i) {
        snprintf(p, sizeof(p), "%s/%s/type", dir, znames[i]); unlink(p);
        snprintf(p, sizeof(p), "%s/%s/temp", dir, znames[i]); unlink(p);
        snprintf(p, sizeof(p), "%s/%s", dir, znames[i]); rmdir(p);
    }
    rmdir(dir);

    /* Live host /sys/class/thermal smoke check (non-intrusive read-only poll) */
    hex2_thermal_init(&t);
    if (t.n_zones > 0) {
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        assert(hex2_thermal_poll(&t) == 0);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double us = (double)(t1.tv_sec - t0.tv_sec) * 1e6 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-3;
        printf("PASS thermal: policy + synthetic sysfs + live poll (%d zones, %.1f us, CPU=%d C NPU=%d C GPU=%d C)\n",
               t.n_zones, us, t.cpu_c, t.npu_c, t.gpu_c);
    } else {
        puts("PASS thermal: policy + synthetic sysfs (no host sysfs zones)");
    }
    hex2_thermal_close(&t);
}

int main(void) {
    test_suffix64();
    test_verify_greedy_cases();
    test_verify_sampled_lossless();
    test_thermal();
    puts("ALL test_spec PASSED");
    return 0;
}
