/* HexEngine v2 - minimal GGUF (v2/v3) reader: tensor directory and the tokenizer's token strings. */

#include "hex2_gguf.h"

#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define GGUF_MAGIC 0x46554747U /* "GGUF" */

enum { V_U8, V_I8, V_U16, V_I16, V_U32, V_I32, V_F32, V_BOOL, V_STR, V_ARR, V_U64, V_I64, V_F64, V_COUNT };

typedef struct {
    const uint8_t *p, *end;
    int bad;
} cur_t;

static int take(cur_t *c, void *dst, size_t n) {
    if (c->bad || (size_t)(c->end - c->p) < n) { c->bad = 1; return -1; }
    if (dst) memcpy(dst, c->p, n);
    c->p += n;
    return 0;
}

static uint32_t u32(cur_t *c) { uint32_t v = 0; take(c, &v, 4); return v; }
static uint64_t u64(cur_t *c) { uint64_t v = 0; take(c, &v, 8); return v; }

/* String: returns a pointer into the mapping (not NUL-terminated) and its length */
static const char *str(cur_t *c, uint64_t *len) {
    *len = u64(c);
    const char *s = (const char *)c->p;
    if (take(c, NULL, (size_t)*len) != 0) { *len = 0; return NULL; }
    return s;
}

static size_t scalar_bytes(uint32_t t) {
    switch (t) {
        case V_U8: case V_I8: case V_BOOL: return 1;
        case V_U16: case V_I16: return 2;
        case V_U32: case V_I32: case V_F32: return 4;
        case V_U64: case V_I64: case V_F64: return 8;
        default: return 0;
    }
}

static void skip_value(cur_t *c, uint32_t t, int depth) {
    if (t == V_STR) { uint64_t n; (void)str(c, &n); return; }
    if (t == V_ARR) {
        const uint32_t et = u32(c);
        const uint64_t n = u64(c);
        if (depth > 2 || et >= V_COUNT) { c->bad = 1; return; }
        const size_t sb = scalar_bytes(et);
        if (sb) {
            if (n > (uint64_t)(c->end - c->p) / sb) { c->bad = 1; return; }
            c->p += n * sb;
            return;
        }
        for (uint64_t i = 0; i < n && !c->bad; ++i) skip_value(c, et, depth + 1);
        return;
    }
    const size_t sb = scalar_bytes(t);
    if (!sb) { c->bad = 1; return; }
    take(c, NULL, sb);
}

static int fail(char *err, size_t n, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    if (err && n) vsnprintf(err, n, fmt, ap);
    va_end(ap);
    return -1;
}

static int keq(const char *k, uint64_t kn, const char *want) { return kn == strlen(want) && memcmp(k, want, kn) == 0; }

void hex2_gguf_free(hex2_gguf_t *g) {
    if (!g) return;
    for (uint64_t i = 0; i < g->n_tensors && g->tensors; ++i) free(g->tensors[i].name);
    free(g->tensors);
    for (uint32_t i = 0; i < g->n_tokens && g->tokens; ++i) free(g->tokens[i]);
    free(g->tokens);
    memset(g, 0, sizeof(*g));
}

int hex2_gguf_open(const char *path, hex2_gguf_t *g, char *err, size_t err_bytes) {
    memset(g, 0, sizeof(*g));
    const int fd = open(path, O_RDONLY);
    struct stat sb;
    if (fd < 0 || fstat(fd, &sb) != 0) {
        if (fd >= 0) close(fd);
        return fail(err, err_bytes, "cannot open %s", path);
    }
    const size_t fsz = (size_t)sb.st_size;
    const uint8_t *map = fsz ? (const uint8_t *)mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0) : (const uint8_t *)MAP_FAILED;
    close(fd);
    if (map == MAP_FAILED) return fail(err, err_bytes, "cannot map %s", path);
    cur_t c = { map, map + fsz, 0 };
    int rc = -1;
    const uint32_t magic = u32(&c), version = u32(&c);
    if (c.bad || magic != GGUF_MAGIC) { fail(err, err_bytes, "%s is not a GGUF file", path); goto out; }
    if (version < 2 || version > 3) { fail(err, err_bytes, "%s: GGUF version %u not supported (need 2 or 3)", path, version); goto out; }
    g->file_size = fsz;
    g->alignment = 32;
    g->n_tensors = u64(&c);
    const uint64_t n_kv = u64(&c);
    if (c.bad || g->n_tensors > fsz / 16U || n_kv > fsz / 16U) { fail(err, err_bytes, "%s: corrupt GGUF header", path); goto out; }
    for (uint64_t i = 0; i < n_kv && !c.bad; ++i) {
        uint64_t kn;
        const char *k = str(&c, &kn);
        const uint32_t t = u32(&c);
        if (c.bad) break;
        if (keq(k, kn, "general.alignment") && t == V_U32) {
            g->alignment = u32(&c);
            if (!g->alignment || (g->alignment & (g->alignment - 1U))) { fail(err, err_bytes, "%s: bad general.alignment", path); goto out; }
        } else if (keq(k, kn, "tokenizer.ggml.tokens") && t == V_ARR) {
            const uint8_t *save = c.p;
            const uint32_t et = u32(&c);
            const uint64_t n = u64(&c);
            if (et != V_STR || n > 0xFFFFFFFFULL || n > fsz) { c.p = save; skip_value(&c, t, 0); continue; }
            g->tokens = (char **)calloc((size_t)n ? (size_t)n : 1U, sizeof(char *));
            if (!g->tokens) { fail(err, err_bytes, "out of memory"); goto out; }
            g->n_tokens = (uint32_t)n;
            for (uint64_t j = 0; j < n && !c.bad; ++j) {
                uint64_t sl;
                const char *s = str(&c, &sl);
                if (c.bad) break;
                g->tokens[j] = (char *)malloc((size_t)sl + 1U);
                if (!g->tokens[j]) { fail(err, err_bytes, "out of memory"); goto out; }
                memcpy(g->tokens[j], s, (size_t)sl);
                g->tokens[j][sl] = '\0';
            }
        } else {
            skip_value(&c, t, 0);
        }
    }
    if (c.bad) { fail(err, err_bytes, "%s: truncated or corrupt GGUF metadata", path); goto out; }
    g->tensors = (hex2_gguf_tensor_t *)calloc(g->n_tensors ? (size_t)g->n_tensors : 1U, sizeof(hex2_gguf_tensor_t));
    if (!g->tensors) { fail(err, err_bytes, "out of memory"); goto out; }
    for (uint64_t i = 0; i < g->n_tensors && !c.bad; ++i) {
        hex2_gguf_tensor_t *t = &g->tensors[i];
        uint64_t nl;
        const char *nm = str(&c, &nl);
        t->n_dims = u32(&c);
        if (c.bad || t->n_dims < 1 || t->n_dims > 4) { c.bad = 1; break; }
        for (int d = 0; d < 4; ++d) t->ne[d] = 1;
        for (uint32_t d = 0; d < t->n_dims; ++d) t->ne[d] = (int64_t)u64(&c);
        t->type = (int)u32(&c);
        t->offset = u64(&c);
        t->name = (char *)malloc((size_t)nl + 1U);
        if (!t->name) { fail(err, err_bytes, "out of memory"); goto out; }
        memcpy(t->name, nm, (size_t)nl);
        t->name[nl] = '\0';
    }
    if (c.bad) { fail(err, err_bytes, "%s: truncated or corrupt GGUF tensor directory", path); goto out; }
    const uint64_t pos = (uint64_t)(c.p - map);
    g->data_offset = (pos + g->alignment - 1U) / g->alignment * g->alignment;
    if (g->data_offset > fsz) { fail(err, err_bytes, "%s: tensor data beyond end of file", path); goto out; }
    rc = 0;
out:
    munmap((void *)map, fsz);
    if (rc != 0) hex2_gguf_free(g);
    return rc;
}

const hex2_gguf_tensor_t *hex2_gguf_find(const hex2_gguf_t *g, const char *name) {
    for (uint64_t i = 0; i < g->n_tensors; ++i)
        if (strcmp(g->tensors[i].name, name) == 0) return &g->tensors[i];
    return NULL;
}
