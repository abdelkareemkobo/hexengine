/*
 * HexEngine v3 (Track C) - Thin host ASR frontend for Cohere Transcribe (cohere_asr).
 *
 * Exact mathematical match to NeMo/CohereAsrFeatureExtractor + DwStridingSubsampling:
 *   1. 16 kHz mono PCM WAV (with downmix + resample if needed) + 0.97 pre-emphasis.
 *   2. Constant zero-padded 512-pt FP64 radix-2 STFT (hop=160, win=400 centered at +56),
 *      GGUF's frontend.window and frontend.mel_filterbank [128 x 257], log(x + 2^-24),
 *      per-feature unbiased normalization over valid_frames = n_samp / 160, last frame zeroed.
 *   3. 8x depthwise-separable Conv2D subsampling:
 *      conv0 (1->256, k=3 s=2 p=1) + ReLU
 *      -> conv2 (dw 256, k=3 s=2 p=1) -> conv3 (pw 256->256) + ReLU
 *      -> conv5 (dw 256, k=3 s=2 p=1) -> conv6 (pw 256->256) + ReLU
 *      -> flatten [T_enc x (256 * 16 = 4096)] (C outer, F' inner)
 *      -> Q4_0 linear enc.pre_encode.out (4096 -> 1280) + bias -> [T_enc x 1280] FP32.
 */

#include "hex2_asr.h"
#include "hex2_quant.h"

#include <arm_neon.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

enum { ASR_SR = 16000, ASR_N_FFT = 512, ASR_HOP = 160, ASR_WIN = 400, ASR_MELS = 128, ASR_FREQ = 257 };

/* FP64 in-place radix-2 Cooley-Tukey FFT (matches transcribe-mel.cpp bit-closely). */
static void fft512_f64(double *re, double *im) {
    const int N = ASR_N_FFT;
    for (int i = 1, j = 0; i < N; ++i) {
        int bit = N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int len = 2; len <= N; len <<= 1) {
        const double ang = -2.0 * M_PI / (double)len;
        const double wlr = cos(ang), wli = sin(ang);
        const int half = len >> 1;
        for (int i = 0; i < N; i += len) {
            double wr = 1.0, wi = 0.0;
            for (int j = 0; j < half; ++j) {
                const double ur = re[i + j], ui = im[i + j];
                const double vr = re[i + j + half] * wr - im[i + j + half] * wi;
                const double vi = re[i + j + half] * wi + im[i + j + half] * wr;
                re[i + j] = ur + vr; im[i + j] = ui + vi;
                re[i + j + half] = ur - vr; im[i + j + half] = ui - vi;
                const double nwr = wr * wlr - wi * wli;
                wi = wr * wli + wi * wlr;
                wr = nwr;
            }
        }
    }
}

/* Load 16-bit PCM WAV -> 16 kHz mono float with 0.97 pre-emphasis applied. */
static float *load_wav_preemph(const char *path, int *out_n, double *out_audio_s) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror("open wav"); return NULL; }
    uint8_t hdr[12];
    if (fread(hdr, 1, 12, f) != 12 || memcmp(hdr, "RIFF", 4) != 0 || memcmp(hdr + 8, "WAVE", 4) != 0) {
        fprintf(stderr, "hex2_asr: not a RIFF/WAVE file: %s\n", path);
        fclose(f);
        return NULL;
    }
    uint32_t sr = 0, data_bytes = 0;
    uint16_t ch = 0, bps = 0, fmt_tag = 0;
    while (!feof(f)) {
        uint8_t chdr[8];
        if (fread(chdr, 1, 8, f) != 8) break;
        uint32_t csz = 0;
        memcpy(&csz, chdr + 4, 4);
        if (memcmp(chdr, "fmt ", 4) == 0 && csz >= 16) {
            uint8_t fmt[16];
            if (fread(fmt, 1, 16, f) != 16) break;
            memcpy(&fmt_tag, fmt + 0, 2);
            memcpy(&ch, fmt + 2, 2);
            memcpy(&sr, fmt + 4, 4);
            memcpy(&bps, fmt + 14, 2);
            if (csz > 16) fseek(f, (long)(csz - 16), SEEK_CUR);
        } else if (memcmp(chdr, "data", 4) == 0) {
            data_bytes = csz;
            break;
        } else {
            fseek(f, (long)((csz + 1U) & ~1U), SEEK_CUR);
        }
    }
    if (fmt_tag != 1U || sr < 8000U || sr > 192000U || ch < 1U || ch > 8U || bps != 16U ||
        data_bytes < (uint32_t)(2U * ch) || (data_bytes % (2U * ch)) != 0 || data_bytes > 256U * 1024U * 1024U) {
        fprintf(stderr, "hex2_asr: expected 16-bit PCM WAV (got fmt=%u sr=%u ch=%u bps=%u bytes=%u)\n",
                fmt_tag, sr, ch, bps, data_bytes);
        fclose(f);
        return NULL;
    }
    const int n_in = (int)(data_bytes / (2U * ch));
    int16_t *pcm = (int16_t *)malloc(data_bytes);
    if (!pcm || fread(pcm, 1, data_bytes, f) != data_bytes) {
        free(pcm);
        fclose(f);
        return NULL;
    }
    fclose(f);

    int n_samp = n_in;
    float *wav = NULL;
    if (sr == ASR_SR && ch == 1U) {
        wav = (float *)malloc((size_t)n_samp * sizeof(float));
        if (!wav) { free(pcm); return NULL; }
        wav[0] = (float)pcm[0] / 32768.0f;
        for (int i = 1; i < n_samp; ++i)
            wav[i] = (float)pcm[i] / 32768.0f - 0.97f * ((float)pcm[i - 1] / 32768.0f);
        free(pcm);
    } else {
        float *src = (float *)malloc((size_t)n_in * sizeof(float));
        if (!src) { free(pcm); return NULL; }
        const float inv = 1.0f / ((float)ch * 32768.0f);
        for (int i = 0; i < n_in; ++i) {
            float acc = 0.0f;
            for (uint16_t c = 0; c < ch; ++c) acc += (float)pcm[(size_t)i * ch + c];
            src[i] = acc * inv;
        }
        free(pcm);
        if (sr != ASR_SR) {
            const double ratio = (double)sr / (double)ASR_SR;
            n_samp = (int)((double)n_in / ratio);
            if (n_samp < 1) n_samp = 1;
            float *rs = (float *)malloc((size_t)n_samp * sizeof(float));
            if (!rs) { free(src); return NULL; }
            if (sr > ASR_SR) {
                for (int i = 0; i < n_samp; ++i) {
                    int a = (int)((double)i * ratio);
                    int b = (int)((double)(i + 1) * ratio);
                    if (b <= a) b = a + 1;
                    if (b > n_in) b = n_in;
                    float acc = 0.0f;
                    for (int k = a; k < b; ++k) acc += src[k];
                    rs[i] = acc / (float)(b - a);
                }
            } else {
                for (int i = 0; i < n_samp; ++i) {
                    const double pos = (double)i * ratio;
                    const int i0 = (int)pos;
                    const int i1 = (i0 + 1 < n_in) ? (i0 + 1) : (n_in - 1);
                    const float frac = (float)(pos - (double)i0);
                    rs[i] = src[i0] * (1.0f - frac) + src[i1] * frac;
                }
            }
            free(src);
            src = rs;
        }
        for (int i = n_samp - 1; i >= 1; --i) src[i] -= 0.97f * src[i - 1];
        wav = src;
    }
    *out_n = n_samp;
    if (out_audio_s) *out_audio_s = (double)n_samp / (double)ASR_SR;
    return wav;
}

/* Compute [T_mel x 128] normalized log-Mel spectrogram. */
static float *compute_mel(const float *wav, int n_samp, const float *fb, const float *win400, int *out_T) {
    const int valid_frames = n_samp / ASR_HOP;
    const int T_mel = valid_frames + 1;
    if (valid_frames < 2) {
        fprintf(stderr, "hex2_asr: audio too short (%d samples)\n", n_samp);
        return NULL;
    }
    float *mel = (float *)calloc((size_t)T_mel * ASR_MELS, sizeof(float));
    if (!mel) return NULL;

    double re[ASR_N_FFT], im[ASR_N_FFT];
    float mag2[ASR_FREQ];
    const double LOG_GUARD = 5.9604644775390625e-8; /* 2^-24 */
    const int left_pad = (ASR_N_FFT - ASR_WIN) / 2; /* 56 */

    for (int t = 0; t < T_mel; ++t) {
        const int center = t * ASR_HOP;
        memset(re, 0, sizeof(re));
        memset(im, 0, sizeof(im));
        for (int k = 0; k < ASR_WIN; ++k) {
            const int idx = center - (ASR_WIN / 2) + k;
            if (idx >= 0 && idx < n_samp) re[left_pad + k] = (double)wav[idx] * (double)win400[k];
        }
        fft512_f64(re, im);
        for (int b = 0; b < ASR_FREQ; ++b) mag2[b] = (float)(re[b] * re[b] + im[b] * im[b]);
        float *mt = mel + (size_t)t * ASR_MELS;
        for (int m = 0; m < ASR_MELS; ++m) {
            const float *fbm = fb + (size_t)m * ASR_FREQ;
            float32x4_t acc = vdupq_n_f32(0.0f);
            int b = 0;
            for (; b + 3 < ASR_FREQ; b += 4) acc = vfmaq_f32(acc, vld1q_f32(fbm + b), vld1q_f32(mag2 + b));
            const double sum = (double)(vaddvq_f32(acc) + fbm[256] * mag2[256]);
            mt[m] = (float)log(sum + LOG_GUARD);
        }
    }

    /* Per-feature unbiased normalization over valid_frames, zeroing trailing padding frame. */
    for (int m = 0; m < ASR_MELS; ++m) {
        double mean = 0.0;
        for (int t = 0; t < valid_frames; ++t) mean += (double)mel[(size_t)t * ASR_MELS + m];
        mean /= (double)valid_frames;
        double var = 0.0;
        for (int t = 0; t < valid_frames; ++t) {
            const double d = (double)mel[(size_t)t * ASR_MELS + m] - mean;
            var += d * d;
        }
        const double inv = 1.0 / (sqrt(var / (double)(valid_frames - 1)) + 1.0e-5);
        for (int t = 0; t < valid_frames; ++t)
            mel[(size_t)t * ASR_MELS + m] = (float)(((double)mel[(size_t)t * ASR_MELS + m] - mean) * inv);
        mel[(size_t)valid_frames * ASR_MELS + m] = 0.0f;
    }
    *out_T = T_mel;
    return mel;
}

static inline float relu_f32(float x) { return x > 0.0f ? x : 0.0f; }

/* Standard Conv2D (1 -> C, k=3 s=2 p=1) + bias + ReLU. Input [H x W], weight [C x 3 x 3]. */
static void sub_conv0_relu(const float *in, const float *w, const float *b, float *out,
                           int C, int H, int W, int OH, int OW) {
    for (int oc = 0; oc < C; ++oc) {
        const float *wk = w + (size_t)oc * 9;
        const float bias = b[oc];
        float *dst = out + (size_t)oc * OH * OW;
        for (int oh = 0; oh < OH; ++oh) {
            for (int ow = 0; ow < OW; ++ow) {
                float sum = bias;
                for (int kh = 0; kh < 3; ++kh) {
                    const int ih = oh * 2 + kh - 1;
                    if (ih < 0 || ih >= H) continue;
                    for (int kw = 0; kw < 3; ++kw) {
                        const int iw = ow * 2 + kw - 1;
                        if (iw < 0 || iw >= W) continue;
                        sum += in[(size_t)ih * W + iw] * wk[kh * 3 + kw];
                    }
                }
                dst[(size_t)oh * OW + ow] = relu_f32(sum);
            }
        }
    }
}

/* Depthwise (k=3 s=2 p=1) + Pointwise (1x1) + ReLU block. */
static void sub_dw_pw_relu(const float *in, const float *dw_w, const float *dw_b,
                           const float *pw_w, const float *pw_b, float *tmp_dw, float *out,
                           int C, int H, int W, int OH, int OW) {
    for (int c = 0; c < C; ++c) {
        const float *src = in + (size_t)c * H * W;
        const float *wk = dw_w + (size_t)c * 9;
        const float bias = dw_b[c];
        float *dst = tmp_dw + (size_t)c * OH * OW;
        for (int oh = 0; oh < OH; ++oh) {
            for (int ow = 0; ow < OW; ++ow) {
                float sum = bias;
                for (int kh = 0; kh < 3; ++kh) {
                    const int ih = oh * 2 + kh - 1;
                    if (ih < 0 || ih >= H) continue;
                    for (int kw = 0; kw < 3; ++kw) {
                        const int iw = ow * 2 + kw - 1;
                        if (iw < 0 || iw >= W) continue;
                        sum += src[(size_t)ih * W + iw] * wk[kh * 3 + kw];
                    }
                }
                dst[(size_t)oh * OW + ow] = sum;
            }
        }
    }
    const int HW = OH * OW;
    for (int oc = 0; oc < C; ++oc) {
        const float *pw = pw_w + (size_t)oc * C;
        const float bias = pw_b[oc];
        float *dst = out + (size_t)oc * HW;
        for (int i = 0; i < HW; ++i) dst[i] = bias;
        for (int ic = 0; ic < C; ++ic) {
            const float wt = pw[ic];
            const float *src = tmp_dw + (size_t)ic * HW;
            const float32x4_t vw = vdupq_n_f32(wt);
            int i = 0;
            for (; i + 3 < HW; i += 4) vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), vw));
            for (; i < HW; ++i) dst[i] += src[i] * wt;
        }
        for (int i = 0; i < HW; ++i) dst[i] = relu_f32(dst[i]);
    }
}

/* Exact FP32 dot product of a Q4_0 row [K] against FP32 x[K]. */
static float dot_q4_0_f32(const uint8_t *row_q4, const float *x, int K) {
    const int nb = K / 32;
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    for (int b = 0; b < nb; ++b) {
        const uint8_t *blk = row_q4 + (size_t)b * 18;
        __fp16 dh;
        memcpy(&dh, blk, 2);
        const float d = (float)dh;
        const uint8_t *qs = blk + 2;
        const float *xb = x + b * 32;
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        for (int j = 0; j < 16; j += 4) {
            const float lo[4] = {
                (float)((qs[j + 0] & 0x0F) - 8), (float)((qs[j + 1] & 0x0F) - 8),
                (float)((qs[j + 2] & 0x0F) - 8), (float)((qs[j + 3] & 0x0F) - 8),
            };
            const float hi[4] = {
                (float)((qs[j + 0] >> 4) - 8), (float)((qs[j + 1] >> 4) - 8),
                (float)((qs[j + 2] >> 4) - 8), (float)((qs[j + 3] >> 4) - 8),
            };
            s0 = vfmaq_f32(s0, vld1q_f32(lo), vld1q_f32(xb + j));
            s1 = vfmaq_f32(s1, vld1q_f32(hi), vld1q_f32(xb + 16 + j));
        }
        acc0 = vfmaq_f32(acc0, s0, vdupq_n_f32(d));
        acc1 = vfmaq_f32(acc1, s1, vdupq_n_f32(d));
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
}

static const void *gguf_ptr(const uint8_t *map, const hex2_gguf_t *g, const char *name, int expect_type) {
    const hex2_gguf_tensor_t *t = hex2_gguf_find(g, name);
    if (!t || (expect_type >= 0 && t->type != expect_type)) {
        fprintf(stderr, "hex2_asr: missing or wrong-type GGUF tensor '%s'\n", name);
        return NULL;
    }
    return map + g->data_offset + t->offset;
}

int hex2_asr_frontend(const char *gguf_path, const hex2_gguf_t *gguf, const char *wav_path,
                      uint32_t max_enc_len, float **out_enc_in, uint32_t *out_T,
                      uint32_t *out_dim, double *out_audio_s) {
    int fd = open(gguf_path, O_RDONLY);
    struct stat sb;
    if (fd < 0 || fstat(fd, &sb) != 0) {
        if (fd >= 0) close(fd);
        perror("hex2_asr: open gguf");
        return -1;
    }
    const size_t fsz = (size_t)sb.st_size;
    const uint8_t *map = (const uint8_t *)mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) { perror("hex2_asr: mmap gguf"); return -1; }

    int rc = -1;
    float *wav = NULL, *mel = NULL, *b1 = NULL, *dw = NULL, *b2 = NULL, *b3 = NULL, *flat = NULL, *out = NULL;
    const float *fb   = (const float *)gguf_ptr(map, gguf, "frontend.mel_filterbank", HEX2_T_F32);
    const float *win  = (const float *)gguf_ptr(map, gguf, "frontend.window", HEX2_T_F32);
    const float *c0w  = (const float *)gguf_ptr(map, gguf, "enc.pre_encode.conv.0.weight", HEX2_T_F32);
    const float *c0b  = (const float *)gguf_ptr(map, gguf, "enc.pre_encode.conv.0.bias", HEX2_T_F32);
    const float *c2w  = (const float *)gguf_ptr(map, gguf, "enc.pre_encode.conv.2.weight", HEX2_T_F32);
    const float *c2b  = (const float *)gguf_ptr(map, gguf, "enc.pre_encode.conv.2.bias", HEX2_T_F32);
    const float *c3w  = (const float *)gguf_ptr(map, gguf, "enc.pre_encode.conv.3.weight", HEX2_T_F32);
    const float *c3b  = (const float *)gguf_ptr(map, gguf, "enc.pre_encode.conv.3.bias", HEX2_T_F32);
    const float *c5w  = (const float *)gguf_ptr(map, gguf, "enc.pre_encode.conv.5.weight", HEX2_T_F32);
    const float *c5b  = (const float *)gguf_ptr(map, gguf, "enc.pre_encode.conv.5.bias", HEX2_T_F32);
    const float *c6w  = (const float *)gguf_ptr(map, gguf, "enc.pre_encode.conv.6.weight", HEX2_T_F32);
    const float *c6b  = (const float *)gguf_ptr(map, gguf, "enc.pre_encode.conv.6.bias", HEX2_T_F32);
    const hex2_gguf_tensor_t *out_wt = hex2_gguf_find(gguf, "enc.pre_encode.out.weight");
    const float *out_b = (const float *)gguf_ptr(map, gguf, "enc.pre_encode.out.bias", HEX2_T_F32);
    if (!fb || !win || !c0w || !c0b || !c2w || !c2b || !c3w || !c3b || !c5w || !c5b || !c6w || !c6b ||
        !out_wt || !out_b) goto done;

    const hex2_gguf_tensor_t *c0_t = hex2_gguf_find(gguf, "enc.pre_encode.conv.0.bias");
    const int C = (int)c0_t->ne[0];
    const int sub_in = (int)out_wt->ne[0];
    const int enc_d  = (int)out_wt->ne[1];
    const uint8_t *out_w_raw = map + gguf->data_offset + out_wt->offset;

    int n_samp = 0, T_mel = 0;
    wav = load_wav_preemph(wav_path, &n_samp, out_audio_s);
    if (!wav) goto done;
    mel = compute_mel(wav, n_samp, fb, win, &T_mel);
    free(wav); wav = NULL;
    if (!mel) goto done;

    const int h1 = (T_mel - 1) / 2 + 1, w1 = (ASR_MELS - 1) / 2 + 1;
    const int h2 = (h1 - 1) / 2 + 1,    w2 = (w1 - 1) / 2 + 1;
    const int h3 = (h2 - 1) / 2 + 1,    w3 = (w2 - 1) / 2 + 1;
    if (C * w3 != sub_in || h3 <= 0 || (uint32_t)h3 > max_enc_len) {
        fprintf(stderr, "hex2_asr: invalid subsampling geometry T_enc=%d (max %u) sub_in=%d vs %d\n",
                h3, max_enc_len, C * w3, sub_in);
        goto done;
    }

    b1 = (float *)malloc((size_t)C * h1 * w1 * sizeof(float));
    dw = (float *)malloc((size_t)C * h2 * w2 * sizeof(float));
    b2 = (float *)malloc((size_t)C * h2 * w2 * sizeof(float));
    b3 = (float *)malloc((size_t)C * h3 * w3 * sizeof(float));
    flat = (float *)malloc((size_t)h3 * sub_in * sizeof(float));
    out = (float *)malloc((size_t)h3 * enc_d * sizeof(float));
    if (!b1 || !dw || !b2 || !b3 || !flat || !out) goto done;

    sub_conv0_relu(mel, c0w, c0b, b1, C, T_mel, ASR_MELS, h1, w1);
    sub_dw_pw_relu(b1, c2w, c2b, c3w, c3b, dw, b2, C, h1, w1, h2, w2);
    sub_dw_pw_relu(b2, c5w, c5b, c6w, c6b, dw, b3, C, h2, w2, h3, w3);

    /* Flatten [C x T_enc x F'] -> [T_enc x (C * F')] (C outer, F' inner). */
    for (int t = 0; t < h3; ++t) {
        for (int c = 0; c < C; ++c) {
            memcpy(flat + (size_t)t * sub_in + (size_t)c * w3,
                   b3 + ((size_t)c * h3 + t) * w3, (size_t)w3 * sizeof(float));
        }
    }

    const size_t row_bytes = hex2_q_row_size(out_wt->type, (uint32_t)sub_in);
    for (int t = 0; t < h3; ++t) {
        const float *xt = flat + (size_t)t * sub_in;
        float *yt = out + (size_t)t * enc_d;
        for (int n = 0; n < enc_d; ++n) {
            if (out_wt->type == HEX2_T_Q4_0) {
                yt[n] = dot_q4_0_f32(out_w_raw + (size_t)n * row_bytes, xt, sub_in) + out_b[n];
            } else if (out_wt->type == HEX2_T_F32) {
                const float *wr = (const float *)out_w_raw + (size_t)n * sub_in;
                float32x4_t acc = vdupq_n_f32(0.0f);
                int k = 0;
                for (; k + 3 < sub_in; k += 4) acc = vfmaq_f32(acc, vld1q_f32(wr + k), vld1q_f32(xt + k));
                float s = vaddvq_f32(acc);
                for (; k < sub_in; ++k) s += wr[k] * xt[k];
                yt[n] = s + out_b[n];
            } else {
                fprintf(stderr, "hex2_asr: unsupported pre_encode.out type %d\n", out_wt->type);
                goto done;
            }
        }
    }

    *out_enc_in = out;
    out = NULL;
    *out_T = (uint32_t)h3;
    *out_dim = (uint32_t)enc_d;
    rc = 0;

done:
    free(out);
    free(flat);
    free(b3);
    free(b2);
    free(dw);
    free(b1);
    free(mel);
    free(wav);
    munmap((void *)map, fsz);
    return rc;
}

void hex2_asr_embed_tok(float *out, const __fp16 *emb_f16, const float *pos_enc,
                        const float *norm_w, const float *norm_b,
                        uint32_t dim, int tok, uint32_t pos, float eps) {
    const __fp16 *e = emb_f16 + (size_t)tok * dim;
    const float *pe = pos_enc + (size_t)pos * dim;
    double mean = 0.0;
    for (uint32_t i = 0; i < dim; ++i) {
        const float v = (float)e[i] + pe[i];
        out[i] = v;
        mean += (double)v;
    }
    mean /= (double)dim;
    double var = 0.0;
    for (uint32_t i = 0; i < dim; ++i) {
        const double d = (double)out[i] - mean;
        var += d * d;
    }
    const float inv = (float)(1.0 / sqrt(var / (double)dim + (double)eps));
    const float mf = (float)mean;
    for (uint32_t i = 0; i < dim; ++i)
        out[i] = (out[i] - mf) * inv * norm_w[i] + norm_b[i];
}

static int find_token(const hex2_gguf_t *g, const char *piece) {
    for (uint32_t i = 0; i < g->n_tokens; ++i)
        if (g->tokens[i] && strcmp(g->tokens[i], piece) == 0) return (int)i;
    return -1;
}

int hex2_asr_build_prompt(const hex2_gguf_t *gguf, const char *lang, int *out_ids, int max_ids) {
    if (!lang || !lang[0]) lang = "en";
    char lang_tok[32];
    snprintf(lang_tok, sizeof(lang_tok), "<|%s|>", lang);
    const char *pieces[10] = {
        "\xE2\x96\x81", "<|startofcontext|>", "<|startoftranscript|>", "<|emo:undefined|>",
        lang_tok, lang_tok, "<|pnc|>", "<|noitn|>", "<|notimestamp|>", "<|nodiarize|>",
    };
    if (max_ids < 10) return -1;
    for (int i = 0; i < 10; ++i) {
        const int id = find_token(gguf, pieces[i]);
        if (id < 0) {
            fprintf(stderr, "hex2_asr: prompt token '%s' not found in GGUF vocab\n", pieces[i]);
            return -1;
        }
        out_ids[i] = id;
    }
    return 10;
}

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

void hex2_asr_print_tokens(const hex2_gguf_t *gguf, const int *ids, int n_ids) {
    int started = 0;
    for (int i = 0; i < n_ids; ++i) {
        const int id = ids[i];
        if (id < 0 || (uint32_t)id >= gguf->n_tokens || !gguf->tokens[id]) continue;
        const char *s = gguf->tokens[id];
        if (s[0] == '<' && s[1] == '|') continue;
        if (s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>' && s[6] == '\0') {
            const int hi = hex_nibble(s[3]), lo = hex_nibble(s[4]);
            if (hi >= 0 && lo >= 0) { putchar((hi << 4) | lo); started = 1; continue; }
        }
        if (!started && strcmp(s, "\xE2\x96\x81") == 0) continue;
        for (const char *q = s; *q; ) {
            if ((uint8_t)q[0] == 0xE2 && (uint8_t)q[1] == 0x96 && (uint8_t)q[2] == 0x81) {
                if (started) putchar(' ');
                q += 3;
            } else {
                putchar(*q++);
                started = 1;
            }
        }
    }
    putchar('\n');
    fflush(stdout);
}
