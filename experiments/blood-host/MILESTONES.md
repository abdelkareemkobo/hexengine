# HexEngine Blood — Verified Baselines & Milestone Scoreboard

> **Rule:** Ideas live in [ARCHITECTURE.md](ARCHITECTURE.md); **progress lives here.** Never start Milestone `N+1` until Milestone `N` clears every hard silicon gate with paired measurements, exact parity, `0` lint, and `<75 °C` NPU thermals. Delete any trick that regresses on live silicon.

---

## 1. Locked Verified Baselines (Snapdragon X2 Elite `qcom,glymur`, 2026-12-23)

| Benchmark | `v0.3` C (`host/`) | Blood `blood-host-exp` (Observed Today) | Delta / Notes |
|---|---:|---:|---|
| **Llama-3.2-1B** Pure NPU (`M=1`, `cpu_frac=0`) | `143.0 tok/s` (`6.99 ms`) | **`219.5 tok/s`** (`4.56 ms`) | **`+53.5%`** (no cold-futex wake) |
| **Llama-3.2-1B** Co-Stream (`.hex2`) | `234.1–251.1 tok/s` | **`239.2 tok/s`** (`4.18 ms`, `0.685 ms` LM) | Within `0–5%`, `679.3 MiB` RSS, `50–52 °C` |
| **Llama-3.2-1B** Direct `.gguf → NPU` (no Python!) | *Requires Python `.hex2`* | **`235.1 tok/s`** (`464.9 ms` warm init) | **`0/64` mismatches** vs `.hex2`, bit-exact |
| **Qwen3-8B `Q4_K_M`** Direct `.gguf → NPU` (`R=2304` auto) | `22.7–23.0 tok/s` (`5,422 MiB` RSS, 12T) | **`27.5 tok/s`** (`1.51 s` warm init, **`4,149 MiB` RSS**) | **`0/32` mismatches**, `0.86×` GGUF RSS, `58–61 °C` |
| **Qwen3-8B `Q4_K_M`** Direct `.gguf → NPU` (`R=3584`) | — | **`32.3 tok/s`** (`1.36 s` warm init, `1.52 ms` 151K LM) | **`+40%` vs `v0.3` C recorded 12T**, `61–64 °C` |
| **Host C code** | `13,303` LOC + `1,196` Py compiler | `167` LOC shim + `219` LOC ISA leaves | `0` lint, `hwkb audit --strict` clean |
| **Verification proofs** | `3,085` LOC C unit tests | **`17 / 17` `pkg/verify` proofs** | Caught 3 real bugs automatically |

---

## 2. Milestone Scoreboard & Hard Pass/Fail Gates

### ✅ M0 — Blood Host Core & Architecture Foundation (DONE)
- [x] `linear struct` hardware pipeline (`CdspSession`, `MappedArena`, `MappedHex2`, `ActiveCdspSlot`, `SoCWorkerPool`)
- [x] Single-source `@derive(abi.C, abi.Wgsl)` actually `#include`d by `fastrpc_shim.c`
- [x] Pure `needs {}` `preflight` + typed `NpuOp` IR verifier + composable `service`/`layer` + `Channel<TokenEvent>`
- [x] **Gate passed:** `234.4 tok/s` (`0` abstraction tax), `0` lint, `14/14` proofs.

### ✅ M1 + M2 — Direct `.gguf → NPU` Multi-Model Core (DONE — 1 Small Follow-Up)
- [x] `MADV_DONTNEED` page-cache drop + `ArmOryonIsa` leaves (`hwkb audit --strict` clean)
- [x] Pure Blood direct `.gguf → NPU` compiler (`Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`) deleting Python `hex2_compile.py`
- [x] **Gate passed:** `Llama-3.2-1B` (`235.1 tok/s`, `0/64` mismatches) AND `Qwen3-8B Q4_K_M` (`32.3 tok/s`, `4,149 MiB` RSS, `0/32` mismatches, `61–64 °C`), `17/17` proofs, `0` lint.
- [ ] **M2 Polish (quick):**
  - Tune `preflight` auto-`R` heuristic so `Qwen3-8B` picks throughput-optimal `R≈3584` (`32.3 tok/s`) automatically instead of minimum-VA `R=2304` (`27.5 tok/s`).
  - Run paired interleaved `Llama-1B` & `Qwen3-8B` vs `v0.3` C under identical profile/thermals and verify 1 additional GGUF arch (e.g., `Gemma`/`Mistral`/`MoE`) with CPU op fallback if needed.
  - Delete unused `c_src/hex2_format.h` (`392` LOC).

### ⬜ M3 — Daily-Driver Usability, Diagnostics & Harness Interop (NEXT)
- **Build:**
  1. Native BPE tokenizer, chat templates, stop tokens, and `pkg/grammar` JSON/tool-call masking (`cpu0–5`).
  2. `pkg/http` OpenAI/Anthropic SSE server (`--serve`) with `pkg/trie` + `pkg/cache` prefix KV reuse and 6-second idle CDSP release/resume.
  3. Built-in `hexnpu diagnose` (layer-by-layer `Reference` vs CDSP bisect + `19.2 MHz` QTimer bottleneck attribution).
  4. C-ABI export (`--emit cdylib --emit-header hexengine.h` → `libhexengine.so`) so `llama.cpp` or any harness can plug into it.
  5. *(Optional zero-C host milestone)* Prototype `pkg/fastrpc-blood` calling `/dev/fastrpc-cdsp` directly (eliminating `libcdsprpc.so` + `LD_LIBRARY_PATH`).
- **Hard Gate:** Run real coding-agent / CLI sessions through it for a full day with **`0` CDSP hangs**, **`0` KV corruption**, exact tool-call JSON, `<75 °C` NPU, `0` lint, and full `pkg/verify` green.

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
