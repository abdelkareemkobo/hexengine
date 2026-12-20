#include "hex2_sampler.h"

#include <math.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

int hex2_sampler_needs_full_vocab(const hex2_sampler_params_t *p) {
    const char *force = getenv("HEX2_SAMPLER_FULL");
    return (force && atoi(force) != 0) || p->temp > 1.5f ||
           (p->temp > 0 && p->top_k > 256) ||
           (p->temp > 0 && p->top_k <= 0 && p->min_p <= 0 && p->top_p >= 0.999f);
}

int hex2_sampler_init(hex2_sampler_t *s, const hex2_sampler_params_t *p) {
    *s = (hex2_sampler_t){ .p = *p };
    if (p->repeat_penalty > 1 && p->repeat_last_n > 0) {
        s->ring = malloc((size_t)p->repeat_last_n * sizeof(int));
        if (!s->ring) return -1;
        s->ring_cap = p->repeat_last_n;
    }
    uint64_t seed = p->seed;
    if (!seed) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        seed = (uint64_t)ts.tv_sec * 1000000000ULL + ts.tv_nsec;
        seed ^= (uint64_t)getpid() << 32;
    }
    /* SplitMix64 expands the seed into the four xoshiro256** state words. */
    for (int i = 0; i < 4; ++i) {
        uint64_t z = (seed += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        s->rng_s[i] = z ^ (z >> 31);
    }
    return 0;
}

void hex2_sampler_free(hex2_sampler_t *s) {
    free(s->ring);
    *s = (hex2_sampler_t){0};
}

void hex2_sampler_accept(hex2_sampler_t *s, int id) {
    if (!s->ring_cap) return;
    s->ring[s->ring_pos++] = id;
    if (s->ring_pos == s->ring_cap) s->ring_pos = 0;
    if (s->ring_len < s->ring_cap) ++s->ring_len;
}

static double uniform01(uint64_t s[4]) {
    const uint64_t x = s[1] * 5;
    const uint64_t result = ((x << 7) | (x >> 57)) * 9;
    const uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = (s[3] << 45) | (s[3] >> 19);
    return (result >> 11) * 0x1p-53;
}

static int in_ring(const hex2_sampler_t *s, int id) {
    for (int i = 0; i < s->ring_len; ++i)
        if (s->ring[i] == id) return 1;
    return 0;
}

/* Worst retained candidate at the root, including the id tiebreak. */
static void sift_down(hex2_logit_pair_t *a, int i, int n) {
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

static int draw(hex2_sampler_t *s, hex2_logit_pair_t *a, int n) {
    qsort(a, (size_t)n, sizeof(*a), hex2_logit_cmp);
    const float max = a[0].logit;
    if (isnan(max)) return -1;
    const float temp = s->p.temp;
    double sum = 0;
    for (int i = 0; i < n; ++i) {
        const float w = a[i].logit == max ? 1.0f : expf((a[i].logit - max) / temp);
        if (i && w < s->p.min_p) { n = i; break; }
        a[i].logit = w;
        sum += w;
    }
    /* Work in units of the maximum weight. Scaling both thresholds by
     * their respective sums avoids two passes of probability division. */
    if (s->p.top_p < 1) {
        const double target = s->p.top_p * sum;
        sum = 0;
        for (int i = 0; i < n; ++i) {
            sum += a[i].logit;
            if (sum >= target) { n = i + 1; break; }
        }
    }
    double u = uniform01(s->rng_s) * sum;
    for (int i = 0; i < n; ++i)
        if ((u -= a[i].logit) < 0) return a[i].id;
    return a[n - 1].id;
}

int hex2_sampler_sample(hex2_sampler_t *s, const hex2_logit_pair_t *cands, const float *logits, int n) {
    if (!s || n <= 0 || (cands && logits) || (!cands && !logits)) return -1;
    const hex2_sampler_params_t *p = &s->p;
    const int greedy = p->temp <= 0;
    const int k = greedy ? 1 : (p->top_k > 0 && p->top_k < n ? p->top_k : n);
    hex2_logit_pair_t local[256];
    hex2_logit_pair_t *a = k <= 256 ? local : malloc((size_t)k * sizeof(*a));
    if (!a) return -1;
    /* Dense membership is O(V + history), even with duplicates in the ring. */
    unsigned char *seen = NULL;
    if (logits && s->ring_len) {
        seen = calloc((size_t)n, 1);
        if (!seen) { if (a != local) free(a); return -1; }
        for (int i = 0; i < s->ring_len; ++i)
            if ((unsigned)s->ring[i] < (unsigned)n) seen[s->ring[i]] = 1;
    }
    for (int i = 0; i < n; ++i) {
        hex2_logit_pair_t x = cands ? cands[i] : (hex2_logit_pair_t){i, logits[i]};
        if (isnan(x.logit)) {
            free(seen);
            if (a != local) free(a);
            return -1;
        }
        if (seen ? seen[i] : in_ring(s, x.id))
            x.logit = x.logit > 0 ? x.logit / p->repeat_penalty : x.logit * p->repeat_penalty;
        if (i < k) {
            a[i] = x;
            if (i + 1 == k && k < n)
                for (int j = k / 2 - 1; j >= 0; --j) sift_down(a, j, k);
        } else if (hex2_logit_cmp(&x, a) < 0) {
            a[0] = x;
            sift_down(a, 0, k);
        }
    }
    const int id = greedy ? a[0].id : draw(s, a, k);
    free(seen);
    if (a != local) free(a);
    return id;
}
