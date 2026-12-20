#ifndef HEX2_GGUF_H
#define HEX2_GGUF_H

/* HexEngine v2 - minimal GGUF (v2/v3) reader: tensor directory and the tokenizer's token strings. */

#include <stddef.h>
#include <stdint.h>

typedef struct {
    char *name;
    uint32_t n_dims;
    int64_t ne[4];      /* ne[0] = elements per row */
    int type;           /* GGUF tensor type (hex2_quant.h HEX2_T_*) */
    uint64_t offset;    /* from the start of the tensor data */
} hex2_gguf_tensor_t;

typedef struct {
    uint64_t file_size;
    uint64_t data_offset;            /* file offset of the tensor data */
    uint32_t alignment;
    uint64_t n_tensors;
    hex2_gguf_tensor_t *tensors;
    uint32_t n_tokens;               /* tokenizer.ggml.tokens (0 if absent) */
    char **tokens;                   /* NUL-terminated copies */
} hex2_gguf_t;

/* Parse the metadata of path; returns 0, or -1 with a message in err */
int hex2_gguf_open(const char *path, hex2_gguf_t *g, char *err, size_t err_bytes);
const hex2_gguf_tensor_t *hex2_gguf_find(const hex2_gguf_t *g, const char *name);
void hex2_gguf_free(hex2_gguf_t *g);

#endif /* HEX2_GGUF_H */
