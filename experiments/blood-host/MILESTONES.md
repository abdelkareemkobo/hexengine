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
| **Qwen3-8B `Q4_K_M`** Direct `.gguf → NPU` (paired `n=32`, auto `R=3584`) | `28.1 tok/s` (`35.59 ms`, `2.10 ms` LM, `2.62 s` `.hex2` load, `8,980.5 MiB` RSS, `52 °C`) | **`34.5 tok/s`** (`28.99 ms`, **`1.43 ms` LM**, **`1.33–1.70 s` direct GGUF compile**, **`4,677 MiB` RSS**, **`143.1 GB/s` DRAM**, `60 °C`) | **`+22.8%` faster decode** (up from `32.0` after P0-1/P1-1 WFET+barrier fixes!), **`1.92×` lower RSS (`-4.3 GiB`)**, `0/16` mismatches |
| **Host C code** | `13,303` LOC + `1,196` Py compiler | `173` LOC shim + `231` LOC ISA leaves (`hex2_format.h` deleted) | `0` lint, `hwkb audit --strict` clean |
| **Verification proofs** | `3,085` LOC C unit tests | **`24 / 24` `pkg/verify` proofs** (`127 proved / 1 checked` hot sketch) + C11 `-Werror` smoke | Caught 5 real bugs automatically (incl. P0-1 cancel race) |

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
- [x] **Independent Audit Hardening (5 P0s + 6 P1s + `AGENTS.md §5` Idioms):** Per-worker `Semaphore` + `workers_done`/`exited_workers` exact-partition end-of-wave barrier & cancel check (P0-1); `Q4_1` & mixed-quant `(gate, up)` activation routing (P0-2); `m_cap`/`pf_cap`/`max_seq`/2 MiB/slice guards + 30s QTimer timeouts + `pthread_timedjoin_np` + old `serve_ctx` join/free on idle wake (P0-3); reject `HybridGpu` (P0-4); loud failures on unsupported arch/RoPE scaling/quant/alignment (P0-5); `lrcpc3` 32× acquire pre-spin before `ldaxr`/`WFET(64)` + `arch=armv8.6-a+fcma` (P1-1, boosting Qwen3-8B `32.0 → 34.5 tok/s` and DRAM `122 → 143.1 GB/s`!); chunked prefill when `n_prompt > pf_cap` (P1-2); zero-alloc `LiveHex2Embed` via `emb_tmp` (P1-3); `OracleGateLayer` repeat-penalty ring sync via `replace_last_accepted` (P1-4); hardened `verify_npu_ir` + KV slab guards (P1-5); subtraction-form `requires` (`127 proved / 1 checked`, `99.1%` loop-proved) + `@cold` slow paths (P1-6); **24/24 `pkg/verify` proofs green**.
- *(Optional zero-C follow-up parked for M4/M5: `pkg/fastrpc-blood` calling `/dev/fastrpc-cdsp` directly.)*

### ⬜ M4 — High-Impact Speed & Memory Multipliers (One at a Time, Paired vs M3)
- **M4a — Unified `StepBatch(M)` on HMX's Flat `M=4..64` Wall (`EAGLE-3` + `Suffix64` + forced-grammar skipping):**
  - **Gate:** `>= 1.8×` real `Qwen3-8B` decode (`>= 58 tok/s`) with exact token parity vs `SafeOracle`.
- **M4b — Adreno X2-90 Offload (`dp4acc` + `21 MiB` GMEM local-read + `UBWC v6` sparse) + `ThermalWrap`:**
  - **Gate:** `30B MoE` or `48K` context runs `>= 1.5×` faster than DDR-only baseline at `<75 °C` NPU / `<68 °C` GPU, with zero CDSP restart on thermal ramp.
- **M4c — On-Device `HxmfV2` Mixed-Precision Packing + `PF03` Overlapped Rotation:**
  - **Gate:** `Qwen3-8B` runs `<= 3.0 GiB` RSS at `>= 42 tok/s` `M=1` with verified PPL parity vs `SafeOracle`.

### ⬜ M5 — Blood-on-DSP & Multimodal Platform (Only After M3 + M4a Clear)
- **M5a:** Port `dsp/hex2_vm.c` control plane to shared `vm_core.blood` (`--emit ir → hexagon-clang -mv81`) and delete `host/hex2_ref_vm.c` — **Gate:** bit-exact + `>=` current DSP step speed.
- **M5b:** Native multimodal (`pkg/audio` Cohere Nano / Parakeet, `pkg/image`) + `pkg/ui` live `19.2 MHz` QTimer SoC Studio (`studio/`).

---

## 3. Anti-Bloat Rules (Every PR / Commit)
1. **Measured wins only:** Any optimization that loses in paired runs (e.g., `LDXR`/`WFET` cache-line ping-pong) gets deleted immediately.
2. **Every change updates Section 1's table** with exact command, power profile, peak temp, RSS, and parity count.
3. **Never touch `host/`** until M3 clears daily-driver reliability.
