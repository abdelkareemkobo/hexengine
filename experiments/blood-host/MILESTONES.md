# HexEngine Blood — Verified Baselines & Milestone Scoreboard

> **Rule:** Ideas live in [ARCHITECTURE.md](ARCHITECTURE.md); **progress lives here.** Never start Milestone `N+1` until Milestone `N` clears every hard silicon gate with paired measurements, exact parity, `0` lint, and `<75 °C` NPU thermals. Delete any trick that regresses on live silicon.

---

## 1. Locked Verified Baselines (Snapdragon X2 Elite `qcom,glymur`, 2026-12-23)

*Thermally-fair paired runs under identical `performance` profile (`power-saver` restored via `trap`), `--spec none`, `<55 °C` peak NPU.*

| Benchmark | `v0.3` C (`host/hex2_main`) | Blood `blood-host-exp` | Delta / Notes |
|---|---:|---:|---|
| **Llama-3.2-1B** Pure NPU (`M=1`, `cpu_frac=0`) | `143.0 tok/s` (`6.99 ms`) | **`219.5 tok/s`** (`4.56 ms`) | **`+53.5%`** (no cold-futex wake) |
| **Llama-3.2-1B** Co-Stream (`.hex2`, paired `n=64`) | `246.8 tok/s` (`4.05 ms`, `2,321 MiB` RSS, `44 °C`) | **`235.0–239.2 tok/s`** (`4.18–4.26 ms`, **`679.5 MiB` RSS**, `46 °C`) | `-3.8%` tok/s, **`3.4×` lower RSS**, bit-exact |
| **Llama-3.2-1B** Direct `.gguf → NPU` (paired `n=64`) | *Requires Python `.hex2` (`1.3 GiB`)* | **`237.3 tok/s`** (`468.7 ms` compile, `1,196.6 MiB` RSS, `47 °C`) | **`0/64` mismatches** vs `.hex2`, `1.94×` lower RSS |
| **Qwen3-8B `Q4_K_M`** Direct `.gguf → NPU` (paired `n=32`, auto `R=3584`) | `28.1 tok/s` (`35.59 ms`, `2.10 ms` LM, `2.62 s` `.hex2` load, `8,980.5 MiB` RSS, `52 °C`) | **`34.1–34.6 tok/s`** (`28.90–29.32 ms`, **`1.46 ms` LM**, **`1.33 s` direct GGUF compile**, **`4,677 MiB` RSS**, `60 °C`) | **`+22.8%` faster decode** (`R=3072`: `34.60 tok/s`, auto `R=3584`: `34.11 tok/s`), **`1.92×` lower RSS (`-4.3 GiB`)**, `0/16` mismatches |
| **Llama-3.2-1B** Direct `.gguf` M4.0 5-pkg firewall (`costream=1408`, `n=64`) | *Requires Python `.hex2`* | **`242.79 tok/s`** (`4.12 ms/tok`, `0.700 ms` LM, `54 °C`) | **`+5.5 tok/s`** over M3, `0` `@export` symbols in `hexnpu_blood`, `0/16` `diagnose` mismatches (`146.25 GB/s` DRAM) |
| **Llama-3.2-1B** Direct `.gguf` M4a `StepBatch(M)` Prose (`n=64`, Pure NPU) | `218.01 tok/s` (`M=1`) | `Suffix64 K=5`: **`250.09 tok/s`** (`36.4%` acc); `EAGLE-3 K=5`: **`282.25 tok/s`** (`3.50 tok/rd`, `52.3%` acc, `64 °C`) | **`+14.7%`** (`Suffix64`) / **`+29.5%`** (`EAGLE-3`), **`0/32` Oracle mismatches**, bit-exact tokens |
| **Llama-3.2-1B** Direct `.gguf` M4a `StepBatch(M)` Code (`prompt=code`, `n=64`) | `214.51 tok/s` (`M=1`) | `Suffix64 K=5`: **`403.97 tok/s`** (`2.48 ms/tok`, `3.32 tok/rd`, `81.5%` acc, `60 °C`) | **`1.88×`** over paired `M=1`, bit-exact tokens |
| **Qwen3-8B `Q4_K_M`** Direct `.gguf` M4a `StepBatch(M)` Natural Text (`auto R=3584`, `n=32`) | `31.30–34.11 tok/s` (`M=1`) | `Suffix64 K=7`: **`31.81 tok/s`** (`1.19 tok/rd`, `22.7%` acc, `47.7 ms` 5-tok TTFT) | Honest prose check: modest n-gram hit rate (`22.7%`) -> `+1.6%` (no regression; HMX vs HVX near-tie flip at tok 5) |
| **Qwen3-8B `Q4_K_M`** Direct `.gguf` M4a `StepBatch(M)` Code (`prompt=code`, `R=2304`, `n=64`) | `32.21–32.63 tok/s` (`M=1`) | `Suffix64 K=7`: **`50.55 tok/s`** (`19.78 ms/tok`, `2.25 tok/rd`, `44.3%` acc, `210`-tok TTFT `1.31 s`, `64.1 °C` NPU) | **`1.55×`** over paired `M=1` (adaptive 12P/17C), **`0/32` Oracle mismatches**, bit-exact tokens |
| **Qwen3-8B `Q4_K_M`** Direct `.gguf` M4a JSON Schema (`prompt=json` / compact, `R=2304`) | — | **`24.39–28.04 tok/s`** (`1.0–1.22 tok/rd`, `forced_grammar=1`, valid JSON `{"city": "Paris"}`) | Real BPE vocab merges `{"` / `":`, while schema-forced skip fires cleanly on unmerged tokens & rolls back cleanly on whitespace |
| **Oryon Gen-3 (12P+6E) Scheduler** (`par_map_dynamic` vs `par_for_chunks_mut`) | — | **`0.1932 ms`** vs `0.2206 ms` (`40 × 256` chunks) | **`+14.1%` faster** work-stealing on heterogeneous 12P+6E cores (`hexnpu_blood bench-dyn`) |
| **Llama-3.2-1B** Direct `.gguf` M4c Zero-Copy Vocab + `HxmfV2` + `Q4_0` KV + LTO (`n=64`) | `1,197 MiB` RSS (M2) / `468.7 ms` cold | Warm HxmfV2 raw: **`94.1 ms`** (`113.5 ms` LZ4); Max RSS: **`262.3 MiB` (`0.26 GiB`)**; `M=1`: **`217.8 tok/s`** (`0.707 ms` LM); `Q4_0` KV: `17→9 MiB` (`216.0 tok/s`); EAGLE-3: **`280.5 tok/s`** (`56 °C`) | **`4.56×` lower RSS vs M2**, **`0/64` Oracle mismatches**, raw sketch beats LZ4 (`19.0` vs `33.3 ms`, `0.9%` compress ratio) |
| **Qwen3-8B `Q4_K_M`** Direct `.gguf` M4c Zero-Copy Vocab + `HxmfV2` + `Q4_0` KV + `--hxmf-mixed` + LTO (`auto R=3584`, `n=32`) | `4,677 MiB` RSS (M3) / `1,504 ms` cold | Warm HxmfV2 (18C parallel): **`356.5 ms`** (`4.22×` faster, arenas `195 ms`, costream `45 ms`); Warm Max RSS: **`1,936–2,028 MiB` (`1.89–1.98 GiB`)**; Cold RSS: **`2.81 GiB`**; LTO `M=1`: **`33.85–34.52 tok/s`** (`+9.4%` vs `30.94` std, `1.33 ms` LM); `Q4_0` KV: `76→40 MiB` (`33.57 tok/s`); `--hxmf-mixed`: `-161.5 MiB` DSP (`13→12` arenas, **`16/16` bit-exact** w/ `Q8_0` KV, **`0/32` Oracle mismatches**); `--hxmf-mixed --kv q4`: **`35.32 tok/s`** (`26.97 ms` DSP); `Suffix64 K=7` Code: **`46.72 tok/s`** (`1.98 GiB` RSS) | **Crushed `<= 3.0 GiB` RSS target by `1.1 GiB` (`-2.26 GiB` vs M3, `4.64×` vs C!)**, `0/32` Oracle mismatches; honest `M=1` ceiling is `~35.3–37.2 tok/s` (`3.12 GB / 116 GB/s = 26.9 ms` DSP floor on 4.6 bpw HVX; `>= 42 tok/s` needs M5a lower-bpw DSP `weight.n:2x`/`weight.c`) |
| **Host C code** | `13,303` LOC + `1,196` Py compiler | `191` LOC shim + `231` LOC ISA leaves (`hex2_format.h` deleted) | `0` lint, `hwkb audit --strict` clean |
| **Verification proofs** | `3,085` LOC C unit tests | **`47 / 47` `pkg/verify` proofs** across 4 pure-Blood packages (`0` lint, `0` dead defs) | Pure `caps: []` `hexnpu_ir` (incl. `Q4_0` KV & hardened `HxmfV2Manifest` v2 `bind.Pack`) & `hexnpu_tok`, BFS+`verify.breaks` KV rollback, `SimClock` 6s idle + 429 + cancel, M4c on-demand sketch + raw cache + `Q6_K→Q4_0` cosine + `"HCS1"` `costream.bin` round-trip |

---

## 2. Milestone Scoreboard & Hard Pass/Fail Gates

### ✅ M0 — Blood Host Core & Architecture Foundation (DONE)
- [x] `linear struct` hardware pipeline (`CdspSession`, `MappedArena`, `MappedHex2`, `ActiveCdspSlot`, `SoCWorkerPool`)
- [x] Single-source `@derive(abi.C, abi.Wgsl)` actually `#include`d by `fastrpc_shim.c`
- [x] Pure `needs {}` `preflight` + typed `NpuOp` IR verifier + composable `service`/`layer` + `Channel<TokenEvent>`
- [x] **Gate passed:** `234.4 tok/s` (`0` abstraction tax), `0` lint, `14/14` proofs.

### ✅ M1 + M2 — Direct `.gguf → NPU` Multi-Model Core + M2 Polish (DONE)
- [x] `MADV_DONTNEED` page-cache drop + `ArmOryonIsa` leaves (`hwkb audit --strict` clean)
- [x] Pure Blood direct `.gguf → NPU` compiler (`Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`) deleting Python `hex2_compile.py`
- [x] **Gate passed:** `Llama-3.2-1B` (`237.3 tok/s`, `0/64` mismatches) AND `Qwen3-8B Q4_K_M` (`32.0–32.3 tok/s`, `4,677 MiB` RSS vs C's `8,980 MiB`, `0/32` mismatches, `54 °C`), `17/17` proofs, `0` lint.
- [x] **M2 Polish:**
  - [x] Tuned `preflight` auto-`R` heuristic (`30%` throughput-optimal first → auto `R=3584` on `Qwen3-8B` → `32.0 tok/s`).
  - [x] Ran thermally-fair paired `Llama-1B` & `Qwen3-8B` vs `v0.3` C (`host/hex2_main`) under identical `performance` profile (`<55 °C`) and recorded exact numbers in Section 1.
  - [x] Deleted unused `c_src/hex2_format.h` (`392` LOC dead leftover).

### ✅ M3 — Daily-Driver Usability, Diagnostics & Harness Interop (DONE)
- [x] **Native GGUF BPE Tokenizer + Chat Templates + Stop Tokens + JSON Schema Constrained Decoding** ([src/tokenizer.blood](src/tokenizer.blood)): reads GPT-2 BPE vocab/merges/special tokens directly from `.gguf` (`Llama-3` & `Qwen3` ChatML templates, `<|eot_id|>`/`<|im_end|>` stops, bit-exact Llama-3 `[128000,791,6864,315,9822,374]`), plus pure-Blood RFC 8259 JSON Schema masking (`GrammarMaskSamplerLayer`) verified against adversarial logits.
- [x] **Built-In `hexnpu diagnose`** ([src/diagnose.blood](src/diagnose.blood)): `OracleGateLayer` parity + NaN/Inf/outlier (`>60k`) audit + `19.2 MHz` QTimer hardware breakdown + live NPU thermal zones + bottleneck recommendation — caught an unsorted top-K argmax bug on first run; verified **`0/16` mismatches, `0` NaNs, `128.3 GB/s` (1B, `62 °C`) & `121.6 GB/s` (8B, `61 °C`)**.
- [x] **`pkg/http` Local Server (`--serve`) + `pkg/trie` Prefix KV + 6s Idle CDSP Release/Resume** ([src/server.blood](src/server.blood)): OpenAI `/v1/chat/completions` (live token-by-token SSE, multi-turn `RadixMap` prefix hits `3/4` reusing `30` tokens, `response_format` JSON Schema + `tools`) and Anthropic `/v1/messages` SSE; verified 6s idle CDSP release (`cdsp_active: false`, `idle_releases: 1`) and transparent resume (`idle_resumes: 1`) via `ActiveCdspSlot`.
- [x] **C-ABI Harness Library (`libhexengine.so` + `generated/hexengine.h`)** ([src/capi.blood](src/capi.blood), [tests/capi_smoke.c](tests/capi_smoke.c)): `blood build hexnpu.hexengine_abi_version --emit cdylib --emit-header generated/hexengine.h -o libhexengine.so` (`733 KB`), verified with `clang -std=c11 -Wall -Wextra -Werror` running live preflight, tokenize/detokenize, JSON Schema check, and live Hexagon v81 generation.
- [x] **M3 Final Audit Hardening (8 P0s + 4 P1s):** Flight ownership `(request_id, conn_id)` + `429` busy guard preventing cross-request KV corruption & mismatched `on_close` teardown; clear `active_kv_tokens` on partial prefill failure + fixed `compute_reusable_prefix` trie gate + bounded/idle-cleared `prefix_trie`; real RFC 3629 lossy UTF-8 (`U+FFFD`) + per-flight `pending_utf8` streaming for split multi-byte Arabic/CJK/emoji; process-wide atomic `ProcessCdspGuard` (`-EBUSY`) in C-ABI; strict GGUF validation in `hexengine_preflight_gguf`; `-34` (`-ERANGE`) small-buffer contract + UTF-8 char-boundary truncation + EOS/EOT stops; RFC 8259 `\uXXXX`/exponents/unpropertied `required`/Complete stop priority in JSON Schema + `400` on malformed requests/schemas; injection-safe `tokenizer_encode_chat` (`allow_special=false` on user text); full Anthropic SSE lifecycle + tool_call name/arguments extraction; `diagnose` error propagation & chunked pure-NPU prefill; **`29/29` proofs green, `0` lint**.
- *(Optional zero-C follow-up parked for M4/M5: `pkg/fastrpc-blood` calling `/dev/fastrpc-cdsp` directly.)*

### ✅ Pre-M4 (M4.0) — 5-Package Capability Firewall, Typed Errors, Unified `EngineRunner` & `SimClock` (DONE)
- [x] **5-Member Capability-Sandboxed Workspace (`workspace.blood`)**: Split into 5 isolated Blood packages — pure `packages/hexnpu_ir` (`caps: []`, `test_caps: []`, ZERO FFI), pure `packages/hexnpu_tok` (`caps: []`, `test_caps: []`, ZERO FFI), hardware-isolated `packages/hexnpu_cdsp` (sole owner of `c_src/`, `FastrpcShim`, `ArmOryonIsa`), `packages/hexnpu_serve` (HTTP/SSE/CLI with ZERO `@export("hexengine_*")` symbols, verified via `nm -D`), and separate optional `packages/hexnpu_cabi` (`libhexengine.so` + `generated/hexengine.h`, `capi_smoke` `-Werror` PASS).
- [x] **Typed Per-Domain Error Enums (`packages/hexnpu_ir/src/errors.blood`)**: Replaced magic negative errno codes with `GgufError`, `SchemaError`, `SessionError`, `PrefillError`, and `SpecError` mapped cleanly to HTTP `400`/`429`/`503`.
- [x] **One Effect-Driven Core Loop (`EngineRunner`) + `SimClock` + `par_map_dynamic` Bench**: Collapsed `diagnose` (`-83 LOC`), `capi` (`-138 LOC`), and `server` (`-197 LOC`) onto unified `hexnpu_cdsp` core (`diagnose` runs via `generate_stream_with_stops` + `OracleGateLayer` + `HiddenAuditLmWrap` + `TelemetryStatsWrap` + `ComputeBackend.last_profile()`); proved 6s idle CDSP release/resume, `429` busy rejection, and cancellation in `< 1 ms` virtual time via `std.tasks.Tasks.Deterministic` + `std.tasks.SimClock`; verified `std.tasks.par_map_dynamic` beats `par_for_chunks_mut` by `+14.1%` (`0.1932 ms` vs `0.2206 ms`) on Oryon 12P+6E.
- [x] **M4.0 Gate passed:** `Llama-3.2-1B` **`242.79 tok/s`** (`>= 234`), `Qwen3-8B` **`34.11 tok/s`** auto-R / **`34.60 tok/s`** `R=3072` (`>= 33.4`), `diagnose` **`0/16`** mismatches (`146.25 GB/s` DRAM), `31/31` proofs PASS, `0` lint, `hwkb audit --strict` clean, `capi_smoke` `-Werror` PASS, `power-saver` restored.

### ✅ M4a — Unified `StepBatch(M)` on HMX Flat `M=4..64` Wall (DONE)
- [x] **Unified `StepBatch(M)` Dispatch + `@derive(std.SoA)` `SpecSlot.SoA` + Adaptive 12P/17C `SoCWorkerPool`**:
  - Multi-token `M = 1..min(m_cap, pf_cap)` decode/verify on Hexagon v81 HMX with exact KV position commit/rollback on partial acceptance (exhaustively proven via BFS model check + `verify.breaks` in [packages/hexnpu_ir/src/spec_tests.blood](packages/hexnpu_ir/src/spec_tests.blood)).
  - Single-weight-read batched co-stream (`blood_dot_q4_0_q8_0_batch`, `blood_dot_q4_k_q8_k_batch`, `blood_dot_q6_k_q8_k_batch`) + adaptive `SoCWorkerPool` wake (`12` Prime cores for `M=1` -> zero `M=1` regression; `17` cores for `M>=2` -> fast batched verify & prefill).
- [x] **Speculative & Forced-Grammar Drafting Wired Across CLI, `diagnose`, AND `--serve`**:
  - Pure `caps: []` **`Suffix64`** n-gram drafter (`--spec suffix --spec-k K`, zero extra weights, works on every model incl. `Qwen3-8B`).
  - Pure `caps: []` **Forced-Grammar Multi-Token `StepBatch(k)` Skipping** (`grammar_propose_forced_tokens`, wired into unified `generate_stream_spec` AND `--serve` JSON Schema flights).
  - Pure-Blood 1-layer **`EAGLE-3`** neural drafter ([packages/hexnpu_cdsp/src/eagle3.blood](packages/hexnpu_cdsp/src/eagle3.blood)) loading `Llama-3.2-1B-Instruct-EAGLE3-Q4_0.gguf` via `pkg/gguf` (`24 ms`) wired to Hexagon `HEX2_STEP_TAP_HIDDEN` 3-layer hidden taps (`[2, 8, 13]`) + exact lossless greedy/Leviathan rejection verification.
- [x] **M4a Gate passed (Honest Paired Silicon Runs):**
  - `Llama-3.2-1B`: Prose `M=1` `218.01 tok/s` -> `Suffix64` **`250.09 tok/s`** (`+14.7%`) / `EAGLE-3` **`280.89 tok/s`** (`+28.8%`, `3.50 tok/rd`, `52.3%` acc, `0/32` Oracle mismatches); Code `M=1` `214.51 tok/s` -> `Suffix64` **`403.97 tok/s`** (`1.88×`, `81.5%` acc, bit-exact); `diagnose --spec eagle3` `0/16` mismatches; `--serve --spec suffix` live SSE + JSON Schema verified (`54 °C`).
  - `Qwen3-8B`: Natural text `M=1` `31.30–34.11 tok/s` vs `Suffix64` **`31.81 tok/s`** (`22.7%` acc); Code (`R=2304`, `n=64`) `M=1` `32.21–32.63 tok/s` -> `Suffix64` **`47.95–49.86 tok/s`** (`1.47×–1.55×`, `2.25 tok/rd`, `44.3%` acc, `0/32` Oracle mismatches, bit-exact); JSON Schema forced-grammar verified (`{"city": "Paris"}`, valid JSON).
- [x] **M4a Audit Hardening (9 P0s + 5 P1s Closed):** Wire-exact OpenAI `"type":"function"` & Anthropic `"type":"message"`/`"type":"text"` encoders; full-distribution lossless Leviathan rejection sampling (`max(0, p-q)`, NaN-safe, positive-support fallback); `suffix64_propose` small/zero-window underflow guard; EAGLE-3 `q_dim` O-projection scratch + full GGUF compatibility checks (`target_hidden`, `GQA`, `tap_layers`, `fc_norm.weight`, `rope_neox`) + `HEX2_WORK_TAP_BYTES` batch bound; `SoCWorkerPool` transient `stage=99` wave-abort recovery + per-layer `evt_next`; bounds-checked `cdsp_read_out_checked` & `cdsp_publish_partial*` (+ `dc_clean`); non-ASCII UTF-8 schema guard + precomputed `forced_cand_toks` + LM-head skip on forced JSON tokens; negative C-ABI error normalization (`capi_neg_err`); process-wide `ProcessCdspGuard` across CLI/diagnose/server/C-ABI; non-stream `last_activity_ms` refresh; dead `sketch_lm_batch_argmax_dynamic` deleted.
  - **`43/43` `pkg/verify` proofs PASS**, `0` lint across all 5 packages, `hwkb audit --strict` clean, `capi_smoke` `-Werror` PASS, `host/` untouched, `power-saver` restored.

### ✅ M4c — `HxmfV2` Automatic Compiled Shader-Cache + Zero-Copy Memory Diet + `HEX2_KV_Q4_0` + `--hxmf-mixed` + LTO (DONE)
- [x] **Zero-Copy On-Demand `token_embd` & Exact FP32 Candidate Rerank (`packages/hexnpu_cdsp/src/gguf_compiler.blood`, `sketch_lm.blood`):**
  - Keeps `.gguf` mapped read-only inside linear `GgufVocabSource` (`MADV_DONTNEED` after compile/sketch) — dequantizes ONLY active `1..M` embedding rows (`8 KiB/tok`) and ONLY top-`K=256` LM-head candidate rows directly in FP32 SIMD (`f32x4.fma`), eliminating `~1.78 GiB` materialized `emb` + `b8` heap on `Qwen3-8B` (`b8=0 MiB, emb=0 MiB`).
  - **Result:** `Qwen3-8B` Warm Max RSS dropped **`4,677 MiB → 1,936–2,028 MiB` (`1.89–1.98 GiB`, `-56%`, `4.6×` lower than C!)**, Cold Max RSS `2.81 GiB` (under `<= 3.0 GiB` even on cold save!), `Llama-3.2-1B` Warm Max RSS **`262.3 MiB` (`0.26 GiB`)**, **`0/64` (1B) & `0/32` (8B) `OracleGateLayer` mismatches**, and LM-head latency dropped **`1.46 ms → 1.33 ms`** (8B) / `0.707 ms` (1B).
- [x] **Native DSP `HEX2_KV_Q4_0` (`--kv q4|q8`, Zero DSP Rebuild):**
  - Wired `HEX2_KV_Q4_0 = 1u32`, `KvFmt`, and exact split-plane `kv_layer_bytes` matching `include/hex2_format.h:319-348` across `hexnpu_ir`, `hexnpu_cdsp`, and `hexnpu_serve`.
  - **Result:** Halves KV slabs live on Hexagon v81 (`Llama-1B`: `17 MiB → 9 MiB` at `216.0 tok/s`; `Qwen3-8B`: `76 MiB → 40 MiB` at `33.57 tok/s`), coherent output on both models with zero NaNs or stalls.
- [x] **Blood-Native `HxmfV2` Automatic Compiled Shader-Cache (`packages/hexnpu_ir/src/hxmf_cache.blood` + `packages/hexnpu_cdsp/src/hxmf_store.blood`):**
  - Pure `caps: []` `@derive(bind.Pack)` `HxmfV2Manifest` with FNV-1a checksum + `src_size`/`mtime_ns`/`ctime_ns`/`ChipProfile` staleness verification; atomic temp-dir + `std.sys.Fs.rename` publish under `$XDG_CACHE_HOME/hexengine/hxmfv2/<key>/`.
  - `4 KiB`-aligned raw DSP arenas (`arena_<i>.bin`, NEVER LZ4-compressed) loaded via 18-core parallel `mmap_ro` → `rpcmem_write` + parallel `dc_clean`, plus parallel `costream.bin` and `pkg/lz4`-capable sketch cache (`--sketch-lz4` / `--sketch-raw` / `--no-cache`).
  - **Empirical LZ4 vs Raw finding:** Whitened FWHT-128 2-bit codes are near-max-entropy (`63.60 → 63.03 MiB` = `0.9%` on 1B; `149.53 → 148.74 MiB` = `0.53%` on 8B), so raw `sketch.bin` is default (`19.0 ms` vs `33.3 ms` LZ4 on 1B) while `pkg/lz4` remains wired & verified.
  - **Result:** `Llama-1B` warm start **`94.1 ms`** (`3.8×` vs cold); `Qwen3-8B` warm start **`356.5 ms`** (`4.22×` vs `1,504 ms` cold `--no-cache`; arenas `195 ms`, costream `45 ms`).
- [x] **`SafeOracle`-Verified Per-Layer Mixed-Precision (`--hxmf-mixed`) + `--opt 3 --lto thin`:**
  - Down-packs 32 middle-layer `Q6_K` `ffn_down` & `attn_v` tensors to `HEX2_W4G32_Q4_0` (`-32.1%` per tensor, **`-161.5 MiB`** off `Qwen3-8B` DSP stream, `13 → 12` arenas) while protecting layer `0`, layer `N-1`, and Q/K/O/gate/up.
  - **Result:** **`16/16` bit-exact tokens** vs unmixed `Q4_K_M` (`0/32` Oracle mismatches); paired with `--kv q4` + `--opt 3 --lto thin` (`+9.4%` over std release on 8B) hits **`35.32 tok/s` `M=1`** (`26.97 ms` DSP, new `M=1` record; honest physical ceiling for `4.6 bpw` HVX is `~35–37 tok/s`, leaving `>= 42 tok/s` `M=1` to M5a lower-bpw HMX `weight.n:2x`/`weight.c`).
- [x] **M4c Audit Hardening & Pure-Blood Repo Cleanup (4-Package Workspace):**
  - Closed all 5 P0 + 7 P1 M4c audit items (`fshim_rpcmem_alloc` bounds + every `arena_sizes[a]` validated; atomic `.old` backup swap on cache publish; `"HCS1"` `costream.bin` magic + trailer checksum + Pass-2 error tracking; parallel 4 MiB-chunk checksums on every arena/sketch/costream + `arena_0[0..168]` header verification; strict GGUF shape/EOF bounds + preallocated `RerankChunk` `0`-alloc rerank).
  - Dropped `packages/hexnpu_cabi`, legacy `.hex2` host runner, unused `lz4` dep (`--sketch-lz4`), duplicate git-tracked Qualcomm SDK headers (`c_src/fastrpc/` staged locally + gitignored like `libcdsprpc.so`), and all 15 dead definitions (`blood lint --dead --entry hexnpu_serve.main packages/` = **`0` dead**); compacted [ARCHITECTURE.md](ARCHITECTURE.md) (`44 KB → 13.8 KB`).
  - **Final Gate passed:** **`47/47` `pkg/verify` proofs PASS**, `0` lint, `0` dead defs across 4 packages, `hwkb audit --strict` (`0` issues), live v2 full-checksummed warm `HxmfV2`: `Llama-1B` **`93.4 ms`** (`301.5 MiB` RSS, `53 °C`), `Qwen3-8B` **`426.3 ms`** (`33.77 tok/s`, **`1.98 GiB` RSS**, **`0/32` Oracle mismatches**, `67 °C`), `host/` untouched (`0` diff), `power-saver` restored.

### ⬜ M4b & M4d — Remaining GPU & Continuous Batching Multipliers (One at a Time, Paired)
- **M4b — Pure-Blood Adreno X2-90 GPU Offload (`pkg/gpu` + `abi.Wgsl` + `dp4acc` + `21 MiB` GMEM `1,281 GB/s`) + Sparse MoE + `ThermalWrap`:**
  - Wire Adreno X2-90 Vulkan `dp4acc` + `GMEM` local-read + `UBWC v6` sparse tiles (`pkg/gpu` CPU simulator tested first) for `Muse-Glimmer-1.5-30B` (`34.9 GiB` UMA) and `48K` context, wire DSP Sparse MoE opcodes (`OP_ROUTER_TOPK` + `OP_EXPERT_FFN`), and add live `ThermalWrap` throttling without CDSP restart.
  - **Gate:** `Muse-30B` or `48K` context runs `>= 1.5×` faster than DDR-only baseline at `<75 °C` NPU / `<68 °C` GPU with zero CDSP restart on thermal ramp.
- **M4d — True Multi-Request Continuous Batching (`--serve` `StepBatch(M)`) + Qwen3-8B Neural Drafter (`EAGLE-3`):**
  - Batch `4–8` concurrent client requests on HMX's flat `M=4..64` wall inside `--serve` (`>= 4×` aggregate throughput), and wire a Qwen3-8B `EAGLE-3` drafter for `3–4 tok/round` speedup on natural prose (not just code/repetitive text).
  - **Gate:** `4` concurrent `--serve` streams achieve `>= 3.2×` aggregate `tok/s` with exact per-client parity; Qwen3-8B prose spec decode achieves `>= 1.8×` vs `M=1`.

### ⬜ M5 — Blood-on-DSP, Native HMX Formats, Zero-C FastRPC & Multimodal `v0.4` Platform
- **M5a — Blood-on-DSP (`vm_core.blood` → `hexagon-clang -mv81`) + Native HMX Formats (`weight.n:2x` / `weight.f8` / `weight.c`) + `PF03`:**
  - Port `dsp/hex2_vm.c` control plane to shared `vm_core.blood` (deleting `host/hex2_ref_vm.c`) with linear `VtcmLease`/`DmaInFlight` double-buffering (`DMA64_BYPASS_CACHES=1` enforced by type) and single-process Host+DSP deterministic `blood test`.
  - Wire true HMX-native `weight.n:2x` (`82.71 TOPS`, `row-sc + FWHT + <0.1% SEG_SRAM` outliers), `weight.f8` (`20.64 TFLOPS` E4M3 FP8), `weight.c` (`256 B` BitNet ternary), and `PF03` overlapped host rotation to eliminate the `9×–30×` grouped-scale HMX penalty.
  - **Gate:** Bit-exact VM parity + `Qwen3-8B` reaches `>= 42–50 tok/s` `M=1` at `<= 3.0 GiB` RSS with verified PPL parity vs `SafeOracle`.
- **M5b — Zero-C `/dev/fastrpc-cdsp` (`pkg/fastrpc-blood`), Native Multimodal & SoC Studio:**
  - Direct Linux `/dev/fastrpc-cdsp` `ioctl`s in pure Blood (drops `fastrpc_shim.c` + `libcdsprpc.so` + `LD_LIBRARY_PATH`).
  - Native multimodal serving: `pkg/audio` (`Cohere Transcribe 2.0` Arabic/English `>= 7.4×` RT via DSP `OP_CONV_DW`/`OP_REL_POS_ATTN`/`OP_CROSS_ATTN`) + `pkg/image` vision/VLMs + native Blood WebSockets / `pkg/grpc` / `pkg/arrow` IPC.
  - `pkg/ui` live `19.2 MHz` QTimer SoC Studio (`studio/`) visualizing NPU/HMX/HVX/DMA/CPU/GPU/thermals live.

### ⬜ M6 — Graduate Pure-Blood Runtime as `HexEngine v0.4`
- Tag `v0.3-c` in git history as the archived C reference ruler and promote the 4-package pure-Blood workspace to repo root as `HexEngine v0.4`.

---

## 3. Anti-Bloat Rules (Every PR / Commit)
1. **Measured wins only:** Any optimization that loses in paired runs (e.g., `LDXR`/`WFET` cache-line ping-pong) gets deleted immediately.
2. **Every change updates Section 1's table** with exact command, power profile, peak temp, RSS, and parity count.
3. **Blood is `v0.4`:** Keep `v0.3-dev` C untouched in git history as a clean benchmark reference until M6 promotion.
