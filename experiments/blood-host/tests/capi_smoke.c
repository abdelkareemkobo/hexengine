#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "hexengine.h"

int main(void) {
    assert(blood_thread_enter() == 0);

    uint32_t ver = hexengine_abi_version();
    printf("[capi_smoke] ABI version: %u\n", ver);
    assert(ver == 1U);

    // 1. JSON Schema grammar validation via C-ABI
    const char *schema =
        "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"},\"temp\":{\"type\":\"integer\"}},"
        "\"required\":[\"city\",\"temp\"],\"additionalProperties\":false}";
    const char *good_json = "{\"city\":\"Paris\",\"temp\":22}";
    const char *bad_json = "{\"city\":\"Paris\",\"wrong\":22}";
    assert(hexengine_grammar_check_json((const uint8_t *)schema, strlen(schema),
                                        (const uint8_t *)good_json, strlen(good_json)) == 1);
    assert(hexengine_grammar_check_json((const uint8_t *)schema, strlen(schema),
                                        (const uint8_t *)bad_json, strlen(bad_json)) == 0);
    printf("[capi_smoke] JSON Schema C-ABI check: PASS (good=1, bad=0)\n");

    // 2. Preflight Llama-3.2-1B (PureNpu) & Qwen3-8B (CoStream R=3584) directly from .gguf
    const char *p1b = "/home/kobo/hexagon/models/Llama-3.2-1B-Instruct-Q4_0.gguf";
    const char *p8b = "/home/kobo/hexagon/models/Qwen3-8B-Q4_K_M.gguf";
    uint32_t fit1 = 0, r1 = 0, fit8 = 0, r8 = 0;
    uint64_t mib1 = 0, mib8 = 0;
    assert(hexengine_preflight_gguf((const uint8_t *)p1b, strlen(p1b), 1024U, &fit1, 1, &r1, 1, &mib1, 1) == 0);
    assert(hexengine_preflight_gguf((const uint8_t *)p8b, strlen(p8b), 1024U, &fit8, 1, &r8, 1, &mib8, 1) == 0);
    printf("[capi_smoke] Preflight 1B: fit=%u R=%u dsp=%llu MiB | 8B: fit=%u R=%u dsp=%llu MiB\n",
           fit1, r1, (unsigned long long)mib1, fit8, r8, (unsigned long long)mib8);
    assert(fit1 == 1U && r1 == 0U);
    assert(fit8 == 2U && r8 == 3584U);

    // 3. Tokenize + detokenize round-trip directly from Llama-3.2-1B .gguf (incl. -ERANGE contract!)
    const char *text = "The capital of France is";
    uint32_t small_ids[2];
    assert(hexengine_tokenize_gguf((const uint8_t *)p1b, strlen(p1b),
                                   (const uint8_t *)text, strlen(text), 1U, small_ids, 2) == -34);
    uint32_t ids[64];
    int32_t n_ids = hexengine_tokenize_gguf((const uint8_t *)p1b, strlen(p1b),
                                            (const uint8_t *)text, strlen(text), 1U, ids, 64);
    assert(n_ids == 6);
    uint8_t tiny_dec[4];
    assert(hexengine_detokenize_gguf((const uint8_t *)p1b, strlen(p1b), ids, (size_t)n_ids, tiny_dec, 4) == -34);
    uint8_t dec[256];
    int32_t n_dec = hexengine_detokenize_gguf((const uint8_t *)p1b, strlen(p1b), ids, (size_t)n_ids, dec, 255);
    assert(n_dec > 0);
    dec[n_dec] = '\0';
    printf("[capi_smoke] Tokenize 1B: %d ids [%u,%u,%u,%u,%u,%u] -> \"%s\" (small-buf -34 OK)\n",
           n_ids, ids[0], ids[1], ids[2], ids[3], ids[4], ids[5], (const char *)dec);
    assert(strcmp((const char *)dec, text) == 0);

    // 4. Live Hexagon v81 generation called directly from C11 via libhexengine.so!
    uint8_t gen[512];
    int32_t n_gen = hexengine_generate_gguf((const uint8_t *)p1b, strlen(p1b),
                                            (const uint8_t *)text, strlen(text), 16U, 0U, gen, 511);
    assert(n_gen > 0);
    gen[n_gen] = '\0';
    printf("[capi_smoke] Live C11->Hexagon v81 gen: \"%s\"\n", (const char *)gen);
    assert(strstr((const char *)gen, "Paris") != NULL);

    blood_thread_leave();
    printf("[capi_smoke] ALL C11 ABI CHECKS PASSED!\n");
    return 0;
}
