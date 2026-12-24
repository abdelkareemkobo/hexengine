/* Standalone CPU test. No model, FastRPC, or DSP session. */
#include "hex2_sampler.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void test_policy(void) {
    unsetenv("HEX2_SAMPLER_FULL");
    hex2_sampler_params_t p = HEX2_SAMPLER_DEFAULTS;
    assert(!hex2_sampler_needs_full_vocab(&p));
    p.temp = 1.5f;
    assert(!hex2_sampler_needs_full_vocab(&p));
    p.temp = 1.501f;
    assert(hex2_sampler_needs_full_vocab(&p));
    p.temp = 0.7f;
    p.top_k = 0;
    p.min_p = 0;
    p.top_p = 0.998f;
    assert(!hex2_sampler_needs_full_vocab(&p));
    p.top_p = 0.999f;
    assert(hex2_sampler_needs_full_vocab(&p));
    p.min_p = 0.01f;
    assert(!hex2_sampler_needs_full_vocab(&p));
    p.min_p = -1;
    p.top_k = 256;
    assert(!hex2_sampler_needs_full_vocab(&p));
    p.top_k = 257;
    assert(hex2_sampler_needs_full_vocab(&p));
    p.top_k = 1;
    assert(!hex2_sampler_needs_full_vocab(&p));
    p.top_k = -1;
    p.temp = 0;
    assert(!hex2_sampler_needs_full_vocab(&p));
    setenv("HEX2_SAMPLER_FULL", "1", 1);
    assert(hex2_sampler_needs_full_vocab(&p));
    setenv("HEX2_SAMPLER_FULL", "0", 1);
    assert(!hex2_sampler_needs_full_vocab(&p));
    unsetenv("HEX2_SAMPLER_FULL");
}

static void test_sampler(void) {
    hex2_sampler_params_t p = HEX2_SAMPLER_DEFAULTS;
    hex2_sampler_t a, b, c;
    const float pos[] = {4, 3, 2};
    const float neg[] = {-1, -1.5f, -2};
    const hex2_logit_pair_t ties[] = {{42, 5}, {8, 5}, {2, 4}};
    p.repeat_penalty = 2;
    p.repeat_last_n = 2;
    assert(!hex2_sampler_init(&a, &p));
    assert(hex2_sampler_sample(&a, ties, NULL, 3) == 8);
    for (int i = 0; i < 5; ++i) assert(hex2_sampler_sample(&a, NULL, pos, 3) == 0);
    hex2_sampler_accept(&a, 0);
    assert(hex2_sampler_sample(&a, NULL, pos, 3) == 1);
    assert(hex2_sampler_sample(&a, NULL, neg, 3) == 1);
    hex2_sampler_accept(&a, 0);
    assert(hex2_sampler_sample(&a, NULL, (float[]){4, 1.5f}, 2) == 0);
    hex2_sampler_accept(&a, 8);
    assert(hex2_sampler_sample(&a, ties, NULL, 3) == 42);
    hex2_sampler_accept(&a, 7);
    assert(hex2_sampler_sample(&a, NULL, pos, 3) == 0);
    hex2_sampler_free(&a);

    p = (hex2_sampler_params_t){.seed = 123, .temp = 1, .top_p = 1};
    assert(!hex2_sampler_init(&a, &p));
    const float huge[] = {10000, 10001, 10000};
    for (int i = 0; i < 100; ++i) {
        a.p = p; a.p.top_k = 1;
        assert(hex2_sampler_sample(&a, ties, NULL, 3) == 8);
        a.p = p; a.p.top_p = 0.5f;
        assert(hex2_sampler_sample(&a, NULL, huge, 3) == 1);
        a.p = p; a.p.min_p = 0.4f;
        assert(hex2_sampler_sample(&a, NULL, huge, 3) == 1);
        a.p = p; a.p.temp = 0.01f; a.p.min_p = 0.05f;
        assert(hex2_sampler_sample(&a, NULL, pos, 3) == 0);
    }
    hex2_sampler_free(&a);
    /* Equal weights make the nucleus boundary and the id tiebreak exact. */
    float flat[1024] = {0};
    hex2_logit_pair_t rev[1024];
    for (int i = 0; i < 1024; ++i) rev[i] = (hex2_logit_pair_t){1023 - i, 0};
    p.top_k = 4; p.top_p = 0.5f; p.min_p = 1;
    assert(!hex2_sampler_init(&a, &p));
    assert(!hex2_sampler_init(&b, &p));
    ++p.seed;
    assert(!hex2_sampler_init(&c, &p));
    int mask = 0, diff = 0;
    for (int i = 0; i < 256; ++i) {
        int x = hex2_sampler_sample(&a, NULL, flat, 1024);
        assert(x == 0 || x == 1);
        assert(x == hex2_sampler_sample(&b, rev, NULL, 1024));
        mask |= 1 << x;
        diff += x != hex2_sampler_sample(&c, NULL, flat, 1024);
    }
    assert(mask == 3 && diff > 0);
    /* Compare a bounded heap over shuffled logits to a full sorted reference. */
    for (int i = 0; i < 1024; ++i) {
        flat[i] = (float)(i * 617 % 1024) / 100;
        rev[i] = (hex2_logit_pair_t){i, flat[i]};
    }
    qsort(rev, 1024, sizeof(*rev), hex2_logit_cmp);
    a.p.top_k = 37;
    b.p.top_k = 0;
    a.p.min_p = b.p.min_p = 0;
    a.p.top_p = b.p.top_p = 1;
    for (int i = 0; i < 64; ++i)
        assert(hex2_sampler_sample(&a, NULL, flat, 1024) == hex2_sampler_sample(&b, rev, NULL, 37));
    hex2_sampler_free(&a);
    hex2_sampler_free(&b);
    hex2_sampler_free(&c);
    /* NaN rejection, all -INFINITY stability, tiny temp without +Inf overflow, and comparator ordering. */
    const hex2_logit_pair_t nan_pair[] = {{0, NAN}, {1, 2.0f}, {2, 1.0f}};
    const float nan_dense[] = {NAN, 2.0f, 1.0f};
    const float neginf[] = {-INFINITY, -INFINITY, -INFINITY};
    assert(hex2_logit_cmp(&nan_pair[0], &nan_pair[1]) > 0);
    assert(hex2_logit_cmp(&nan_pair[1], &nan_pair[0]) < 0);
    assert(hex2_logit_cmp(&nan_pair[0], &nan_pair[0]) == 0);
    p = (hex2_sampler_params_t){.seed = 99, .temp = 0.0f, .top_p = 1.0f};
    assert(!hex2_sampler_init(&a, &p));
    assert(hex2_sampler_sample(&a, nan_pair, NULL, 3) == -1);
    assert(hex2_sampler_sample(&a, NULL, nan_dense, 3) == -1);
    assert(hex2_sampler_sample(&a, NULL, neginf, 3) == 0);
    a.p.temp = 0.7f;
    assert(hex2_sampler_sample(&a, nan_pair, NULL, 3) == -1);
    assert(hex2_sampler_sample(&a, NULL, nan_dense, 3) == -1);
    int inf_id = hex2_sampler_sample(&a, NULL, neginf, 3);
    assert(inf_id >= 0 && inf_id < 3);
    /* Very small temp must not overflow logits to +Inf and cause spurious ties. */
    a.p.temp = 1e-38f;
    for (int i = 0; i < 32; ++i) assert(hex2_sampler_sample(&a, NULL, pos, 3) == 0);
    hex2_sampler_free(&a);
    puts("PASS sampler: greedy, repeat window, filters, dense/sparse seeds, full-vocab policy, NaN/tiny-temp");
}

enum { K = 2048, V = 16384, TOP = 256, TRIALS = 30 };

static uint32_t random_u32(void) {
    static uint32_t x = 0x46574854;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return x;
}

/* Sum of twelve uniforms, approximately normal with unit variance. */
static float normal(void) {
    int sum = 0;
    for (int i = 0; i < 3; ++i) {
        uint32_t x = random_u32();
        for (int j = 0; j < 4; ++j) { sum += x & 255; x >>= 8; }
    }
    return (sum - 1530) / 256.0f;
}

static float quantize(const float *h, int8_t *q) {
    float m = 0;
    for (int i = 0; i < K; ++i) m = fmaxf(m, fabsf(h[i]));
    const float inv = m > 0 ? 127.0f / m : 0;
    for (int i = 0; i < K; ++i) q[i] = (int8_t)lrintf(h[i] * inv);
    return m / 127.0f;
}

/* Independent probability reference. No top-k truncation beyond the input. */
static int distribution(const hex2_logit_pair_t *sorted, int n, double *prob) {
    double sum = 0;
    memset(prob, 0, V * sizeof(*prob));
    for (int i = 0; i < n; ++i) {
        double w = exp(((double)sorted[i].logit - sorted[0].logit) / 0.7);
        if (w < 0.05) { n = i; break; }
        prob[sorted[i].id] = w;
        sum += w;
    }
    double prefix = 0;
    int keep = 0;
    while (keep < n && prefix < 0.9 * sum) prefix += prob[sorted[keep++].id];
    for (int i = 0; i < n; ++i) {
        int id = sorted[i].id;
        prob[id] = i < keep ? prob[id] / prefix : 0;
    }
    return keep;
}

/* With a single nonzero channel the coarse and exact rankings coincide.
 * The strongest 256 rows all live in one scan claim. Every local prefix
 * and every phase-4 score must reach the result, even on one thread. */
static void test_coverage(void) {
    enum { D = 128, N = 1024 };
    int8_t w[D*N] = {0}, packed[D*N], q[2*D] = {1}, a[16*D];
    float h[D] = {1}, scale[2] = {1, 0}, s8[N];
    int32_t dots[N];
    for (int i = 0; i < N; ++i) {
        w[i*D] = 1;
        s8[i] = (float)(i + 1);
    }
    hex2_sme_pack_i8(w, packed, N, D);
    hex2_sme_pack_i8(q, a, 1, D);
    hex2_lmsk_t *sk = hex2_lmsk_build(packed, s8, D, N, 128, TOP);
    assert(sk);
    hex2_logit_pair_t out[TOP];
    for (int i = 0; i < 100; ++i) {
        int nt = (i * 13 % 23) - 2;
        if (i % 3 == 0) hex2_sme_prewake(50000, 1000);
        assert(hex2_lmsk_topk_logits(sk, h, q, scale, nt, out, TOP) == TOP);
        for (int j = 0; j < TOP; ++j)
            assert(out[j].id == N - 1 - j && out[j].logit == N - j);
        float best;
        assert(hex2_sme_lmhead_argmax(a, packed, s8, dots, D, N, 18 - nt, &best) == N - 1);
        assert(best == N);
    }
    hex2_lmsk_free(sk);
    sk = hex2_lmsk_build(packed, s8, D, N, 8, 333);
    hex2_logit_pair_t wide[333];
    assert(sk && hex2_lmsk_topk_logits(sk, h, q, scale, 1, wide, 333) == 333);
    for (int i = 0; i < 333; ++i) assert(wide[i].id == N - 1 - i);
    hex2_lmsk_free(sk);
    /* Small vocab V < k_global (e.g. N=96 < 256). */
    enum { SMALL_N = 96 };
    int8_t sw[D * SMALL_N] = {0}, spacked[D * SMALL_N];
    float ss8[SMALL_N];
    for (int i = 0; i < SMALL_N; ++i) { sw[i * D] = 1; ss8[i] = (float)(i + 1); }
    hex2_sme_pack_i8(sw, spacked, SMALL_N, D);
    sk = hex2_lmsk_build(spacked, ss8, D, SMALL_N, 128, TOP);
    assert(sk && hex2_lmsk_topk_logits(sk, h, q, scale, 4, out, TOP) == SMALL_N);
    for (int i = 0; i < SMALL_N; ++i) assert(out[i].id == SMALL_N - 1 - i && out[i].logit == SMALL_N - i);
    hex2_lmsk_free(sk);
    puts("PASS 100 mixed-size dispatch pairs: all 256 expected IDs and logits (+ small vocab V<256)");
}

static void test_head(void) {
    int8_t *w = aligned_alloc(64, V * K), *B8 = aligned_alloc(64, V * K);
    assert(w && B8);
    static float s8[V], exact[V];
    static int32_t dots[2 * V];
    static hex2_logit_pair_t full[V];
    static double ref[V], sparse[V];
    for (int v = 0; v < V; ++v) {
        s8[v] = 0.0016f * (0.8f + (random_u32() % 401) * 0.001f);
        for (int i = 0; i < K; ++i)
            w[v*K + i] = (int8_t)lrintf(fminf(127, fmaxf(-127, 28 * normal())));
    }
    hex2_sme_pack_i8(w, B8, V, K);
    free(w);
    hex2_lmsk_t *sk = hex2_lmsk_build(B8, s8, K, V, 128, TOP);
    assert(sk);
    float h[K], residual[K], scale[2];
    int8_t q[2*K], packed[16*K];
    hex2_logit_pair_t out[TOP];
    double min_mass = 1, max_tv = 0;
    float max_err = 0;
    int multi = 0;
    const int counts[] = {1, 18, 2, 0, 4, 99, 7, 3, 16, 12};
    for (int r = 0; r < TRIALS; ++r) {
        const int threads = counts[r % 10];
        /* Scale mixture plus eight large, randomly located outlier channels. */
        for (int i = 0; i < K; ++i) h[i] = normal() * ((random_u32() % 32) ? 1 : 3);
        for (int i = 0; i < 8; ++i)
            h[i * 256 + random_u32() % 256] = (random_u32() & 1 ? 1 : -1) * (18.0f + random_u32() % 21);
        scale[0] = quantize(h, q);
        for (int i = 0; i < K; ++i) residual[i] = h[i] - scale[0] * q[i];
        scale[1] = quantize(residual, q + K);
        hex2_sme_pack_i8(q, packed, 2, K);
        hex2_sme_prewake(100000, 10000);
        hex2_sme_lmhead_i8(packed, B8, dots, 2, K, V, counts[(r+1) % 10]);
        for (int v = 0; v < V; ++v) {
            exact[v] = s8[v] * (scale[0] * dots[v] + scale[1] * dots[V + v]);
            full[v] = (hex2_logit_pair_t){v, exact[v]};
        }
        qsort(full, V, sizeof(*full), hex2_logit_cmp);
        int n = hex2_lmsk_topk_logits(sk, h, q, scale, threads, out, TOP);
        assert(n == TOP && out[0].id == full[0].id);
        unsigned char seen[V] = {0};
        for (int i = 0; i < n; ++i) {
            int id = out[i].id;
            assert((unsigned)id < V && !seen[id]);
            seen[id] = 1;
            assert(!i || out[i-1].logit > out[i].logit ||
                   (out[i-1].logit == out[i].logit && out[i-1].id < id));
            float err = fabsf(out[i].logit - exact[id]);
            assert(err < 1e-4f);
            max_err = fmaxf(max_err, err);
        }
        multi += distribution(full, V, ref) > 1;
        distribution(out, n, sparse);
        double mass = 0, tv = 0;
        for (int v = 0; v < V; ++v) {
            if (seen[v]) mass += ref[v];
            tv += 0.5 * fabs(ref[v] - sparse[v]);
        }
        assert(mass >= 0.999 && tv < 1e-3);
        min_mass = fmin(min_mass, mass);
        max_tv = fmax(max_tv, tv);
        hex2_sampler_params_t p = {.temp = 0.7f, .top_p = 0.9f, .min_p = 0.05f, .seed = r + 1};
        hex2_sampler_t a, b;
        assert(!hex2_sampler_init(&a, &p) && !hex2_sampler_init(&b, &p));
        int id = hex2_sampler_sample(&a, NULL, exact, V);
        assert(id == hex2_sampler_sample(&b, out, NULL, n) && ref[id] > 0);
        hex2_sampler_free(&a);
        hex2_sampler_free(&b);
        float val;
        assert(hex2_lmsk_argmax(sk, h, q, scale, threads, &val) == full[0].id);
        assert(fabsf(val - full[0].logit) < 1e-4f);
    }
    assert(multi > 0);
    printf("PASS K=%d V=%d: top-1 %d/%d, %d sorted unique scores, max error %.9g\n",
           K, V, TRIALS, TRIALS, TOP * TRIALS, max_err);
    printf("PASS filtered mass min=%.9f, TV max=%.9g, multi-token nuclei=%d/%d\n",
           min_mass, max_tv, multi, TRIALS);

    /* Tie at every cutoff, including all extra claims. Check clamping,
     * changing participation and pre-wake cancellation on successive calls. */
    memset(h, 0, sizeof(h));
    memset(q, 0, sizeof(q));
    assert(!hex2_lmsk_topk_logits(sk, h, q, scale, 1, out, 0));
    assert(!hex2_lmsk_topk_logits(NULL, h, q, scale, 1, out, TOP));
    for (int i = 0; i < 20; ++i) {
        hex2_sme_prewake(1000, 1000);
        if (i & 1) hex2_sme_prewake(0, 0);
        int n = hex2_lmsk_topk_logits(sk, h, q, scale, counts[i % 10], out, i & 1 ? 7 : TOP + 1);
        assert(n == (i & 1 ? 7 : TOP));
        for (int j = 0; j < n; ++j) assert(out[j].id == j && out[j].logit == 0);
        assert(hex2_lmsk_argmax(sk, h, q, scale, counts[i % 10], NULL) == 0);
    }
    hex2_lmsk_free(sk);
    free(B8);
    puts("PASS thread clamping, pre-wake, ties and output limits");
}

/* Regression check for hugepage-backed (>= 2 MiB) sketch allocation,
 * Perf/Prime heterogeneous + tail-tapered chunking (bulk, <=256, <=64, and
 * partial final 32-row block), and exact Top-256 parity across thread counts. */
static void test_sketch_huge_chunking(void) {
    enum { HK = 1024, HN = 9577, HPAD = ((HN + 31) / 32) * 32 }; /* nblk=300, codes=2.4 MiB >= 2 MiB */
    assert(!hex2_lmsk_build(NULL, NULL, HK, HN, 128, TOP));
    int8_t *w = calloc((size_t)HPAD * HK, 1);
    int8_t *B8 = aligned_alloc(64, (size_t)HPAD * HK);
    float *s8 = calloc(HPAD, sizeof(float));
    float *h = calloc(HK, sizeof(float));
    int8_t *q = calloc(2U * HK, 1);
    assert(w && B8 && s8 && h && q);
    h[0] = 1.0f;
    q[0] = 1;
    /* Place the exact Top-256 across bulk (blocks 0..43), mid-tail (44..235),
     * fine-tail (236..298), and the partial final block (rows 9568..9576). */
    int expected[TOP];
    for (int i = 0; i < HN; ++i) {
        w[(size_t)i * HK] = 1;
        s8[i] = 1.0f + (float)i * 1e-4f;
    }
    int pos = 0;
    for (int i = 0; i < 9; ++i) expected[pos++] = HN - 1 - i;              /* partial last block */
    for (int i = 0; i < 83; ++i) expected[pos++] = (298 - (i % 63)) * 32 + (i / 63); /* rem <= 64 */
    for (int i = 0; i < 82; ++i) expected[pos++] = (235 - i * 2) * 32 + (i & 31);    /* rem <= 256 */
    for (int i = 0; i < 82; ++i) expected[pos++] = (i % 43) * 32 + (i / 43) * 7;     /* bulk */
    assert(pos == TOP);
    for (int i = 0; i < TOP; ++i) s8[expected[i]] = 1000.0f + (float)(TOP - i);
    hex2_sme_pack_i8(w, B8, HPAD, HK);
    free(w);

    assert(!hex2_lmsk_build(B8, s8, 64, HN, 128, TOP));
    assert(!hex2_lmsk_build(B8, s8, HK, 0, 128, TOP));
    assert(!hex2_lmsk_build(B8, s8, HK, HN, 0, TOP));
    hex2_lmsk_t *sk = hex2_lmsk_build(B8, s8, HK, HN, 128, TOP);
    assert(sk && hex2_lmsk_bytes(sk) >= 2U * 1024U * 1024U);

    const float scale[2] = {1.0f, 0.0f};
    const int counts[] = {1, 6, 12, 17, 18};
    hex2_logit_pair_t out[TOP];
    for (int c = 0; c < 5; ++c) {
        int nt = counts[c];
        if (c == 2) hex2_sme_prewake(50000, 10000);
        int n = hex2_lmsk_topk_logits(sk, h, q, scale, nt, out, TOP);
        assert(n == TOP);
        for (int i = 0; i < TOP; ++i)
            assert(out[i].id == expected[i] && fabsf(out[i].logit - s8[expected[i]]) < 1e-4f);
        float best = 0.0f;
        assert(hex2_lmsk_argmax(sk, h, q, scale, nt, &best) == expected[0]);
        assert(fabsf(best - s8[expected[0]]) < 1e-4f);
    }
    hex2_lmsk_free(sk);
    free(B8); free(s8); free(h); free(q);
    puts("PASS hugepage sketch (>=2 MiB) + Perf/tail chunking: exact Top-256 parity across 1..18 threads");
}

int main(void) {
    test_policy();
    test_sampler();
    hex2_sme_set_main_cpu(6);
    test_coverage();
    test_sketch_huge_chunking();
    test_head();
    return 0;
}
