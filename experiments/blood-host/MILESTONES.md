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
| **Host C code** | `13,303` LOC + `1,196` Py compiler | `187` LOC shim + `231` LOC ISA leaves (`hex2_format.h` deleted) | `0` lint, `hwkb audit --strict` clean |
| **Verification proofs** | `3,085` LOC C unit tests | **`43 / 43` `pkg/verify` proofs** across 5 workspace packages + C11 `-Werror` smoke | Pure `caps: []` `hexnpu_ir` & `hexnpu_tok`, BFS+`verify.breaks` KV rollback, `SimClock` 6s idle + 429 + cancel, P0-1..P0-9 audit regression proofs |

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

### ⬜ M4b–M4d — Remaining Speed, Memory, GPU & Serving Multipliers (One at a Time, Paired)
- **M4c — `HxmfV2` Automatic Compiled Shader-Cache + Zero-Copy Memory Diet + `HEX2_KV_Q4_0` + `2 MiB` THP Sketch *(IN PROGRESS)*:**
  - Zero-copy `mmap_ro` `token_embd` & on-demand exact FP32 candidate rerank, native DSP `HEX2_KV_Q4_0` (`48K` context), `@derive(bind.Pack)` + `pkg/lz4` automatic `HxmfV2` disk cache (`<80–250 ms` warm start), `--hxmf-mixed` `SafeOracle`-verified down-packing, `--lto thin --opt 3`, and `2 MiB` THP sketch (`MADV_HUGEPAGE`).
  - **Gate:** `Qwen3-8B <= 3.0 GiB` RSS, dramatic warm-load speedup over `~2.3 s` cold compile, verified `SafeOracle` parity (`0` mismatches), and parity/win vs `v0.3-dev` `M=1`.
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
- Tag `v0.3-c` in git history as the archived C reference ruler and promote the 5-package pure-Blood workspace to repo root as `HexEngine v0.4`.

---

## 3. Anti-Bloat Rules (Every PR / Commit)
1. **Measured wins only:** Any optimization that loses in paired runs (e.g., `LDXR`/`WFET` cache-line ping-pong) gets deleted immediately.
2. **Every change updates Section 1's table** with exact command, power profile, peak temp, RSS, and parity count.
3. **Blood is `v0.4`:** Keep `v0.3-dev` C untouched in git history as a clean benchmark reference until M6 promotion.
