# HexEngine v0.2 - Hardened Core Design & Anti-Bloat Constitution

## 1. Mission & Scope
- **Primary target:** Clean, lean, Snapdragon-first inference core (`Hexagon v81` + `18-Core Oryon` + `Adreno X2-90`), easily portable across Snapdragon generations (`v73`–`v81`) via runtime hardware-capability detection.
- **Inputs:** Runs standard **LLM GGUFs** byte-exactly (zero PPL loss) **and** native `.hex2` SoC-first formats.
- **Public release discipline:**
  - Only confirmed, hardened, reproducible runtime primitives and verified improvements ship in `hexengine-public` - zero external `libggml` dependency, zero hardcoded machine paths, and every experimental dead end pruned once a winner is proven.

## 2. The 3-Layer Core Architecture (Zero Per-Model Bloat)
1. **Layer 1 - Hardened Silicon Core (`dsp/` + `host/`, target `<3K LOC` DSP):**
   - Executes ONLY ~10 generic silicon primitives (`Matmul`, `Norm`, `Attn/CrossAttn/RelPosAttn`, `SwiGLU/GeGLU`, `Conv1D_DW`, `RouterTopK`, `Sync`).
   - **Hard rule:** Zero `if (arch == ...)` model branches inside DSP kernels.
   - **Format boundary:** Keep only the tight silicon-native format set (`W4G32`, `W6G16`, `W8G32`, plus optional native SoC formats like `FP8`/`n:2x`/`Bitplane`); normalize rare GGUF quants in the compiler/loader rather than multiplying DSP unpackers.
2. **Layer 2 - 2–3 Metadata-Driven Family Builders (~350 LOC total, NOT 1 recipe per model):**
   - **Universal Decoder Transformer (~150 LOC):** Covers dense & MoE LLMs (`Llama`, `Qwen2/3`, `Mistral`, `Gemma`, `Phi`, `Cohere Command`, `Inkling-2-Mini`, `Qwen3-MoE`, `Mixtral`) via metadata flags (`has_bias`, `has_qk_norm`, `rope_type`, `act_type`, `norm_type`, `n_experts`, `swa_window`).
   - **Encoder–Decoder ASR (~150 LOC):** Covers `Cohere Transcribe 2.0` (Nano & 2B), `Parakeet`, `FastConformer` (host audio frontend + 1-sync autonomous NPU encoder/decoder).
   - **Hybrid Recurrent/SSM (optional, ~100 LOC):** Only when Mamba/GDN models are targeted.
3. **Layer 3 - Opt-In, Self-Gated Optimization Passes (Lean Planner, ~250 LOC total):**
   - **Safe Core is Always the Oracle:** With every optional pass OFF, Layer 1 + Layer 2 run any supported model cleanly at exact GGUF quality.
   - **Every Trick is Opt-In & Verified on the Target Model:** A trick that helps Llama-1B (e.g. `cpu_frac=0.20`, 2-bit LM sketch) may hurt a tiny 0.5B model or a MoE. Never force a trick blindly:
     - *Load-time bytecode passes* (`FFN split`, `fusion`, `precision`) are toggled by a tiny per-`(model, chip)` **tuning profile** (JSON/flags, e.g. `cpu_frac`, `lm_mode`, `pf_mode`), NOT hardcoded assumptions.
     - *Optional quick auto-check / profile cache:* first run on an unseen model (or offline profile tuning) can test candidate passes for ~1s, verify quality + speed win + `<75 °C` thermals, and cache the 5-line winning profile - keeping the runtime tiny (~80 LOC profile reader).
   - **Load-time hardware capability struct (`hex2_hw_caps_t`):** Queries `dsp_arch`, `vtcm_bytes`, `has_hmx`, `has_sme`, `has_adreno_gmem`, and core cluster masks once at session init - zero per-chip `#ifdef` spaghetti across Snapdragon `v73–v81`.
   - **Per-step regime dispatch (1 branch per step, never per op):** Switches cleanly on `(M, kv_len, U_experts)` and dynamic activation outlier checks (`|h|` exact channels, FP32 fallback on spike rows).

## 3. Optimization Taxonomy & Future Plugin Hook (Parked for Post-v2 Core)
Every optimization proven across our models (Llama, Qwen2.5/3, JetBrains Mellum 2 / Junie / Inkling-2-Mini, Qwen4-35B-A3B, Cohere Transcribe 2.0) splits into 3 clean buckets:
- **Core (always built-in, universal):** 1-sync CDSP VTCM VM + `DMA64` `dmlink/dmpoll` ring, exact GGUF tiles (`W4G32/W6G16/W8G32`), `256 MiB` multi-arena slabs, NPU+CPU FFN co-streaming, `18C SME` (or NEON) LM-head, FP8/Q8_0 tiered KV (`VTCM` → `FlexCache` → `Adreno GMEM`/`DDR`), RAM/SSD prefix KV, `cpu0–5` grammar masking.
- **Family-class plugins (post-v2):** Hybrid SWA+Full KV tiering (Mellum 2/Inkling, Gemma, Mistral), Sparse MoE (`n_experts > 0`: VTCM router + grouped reuse + `U ≤ U_max` verify), Hybrid Recurrent/SSM (async `CPU ‖ NPU` GDN/ShortConv), Conformer ASR (`BatchNorm` folding + `OP_CONV_DW` + `OP_REL_POS_ATTN` + `OP_CROSS_ATTN`).
- **Checkpoint/workload external hooks & profiles (never hardcoded):** Companion drafters (`EAGLE-3`, `DSpark`, `MTP`) and `Suffix64` plug into one generic `verify(M=K, U_max)` hook; per-model split/precision settings live in a 5-line per-`(model, chip)` JSON profile; outlier handling (`amax > 60000` FP32 row fallback, top-8 `|h|` exact channels) stays data-driven.
- **Parked plugin interface (`hex2_plugin_t` - revisit after v2 core is complete):** 3 hooks (`can_apply(model, hw_caps)`, `rewrite_plan(plan)`, `override_op(step_ctx)`). Keeps core untouched and cleanly separates built-in passes from external `.so` plugins.

## 4. Gap #1 Locked UX Design (Tokenizer, Sampling, `4K–48K` Context)
- **Token-ID Pure Core + Universal Edge Tokenizer:** `host/` and `dsp/` stay 100% token-ID in / token-ID out (zero 5K-line C regex/Unicode/Jinja2 tokenizer bloat). Tokenization + chat templates live at the thin front-end edge via HuggingFace `tokenizers` / `tokenizer.json` (with GGUF→`tokenizer.json` extraction when only a `.gguf` exists; optional C-ABI `libhex2_tok.so` for native CLI/Studio).
- **Sketch → Exact Top-256 Sampler:** Rescore Top-256 sketch candidates in exact INT8 (`~0.63 ms` total) and apply `temp / top_k / top_p / min_p / repeat_penalty` + `cpu0–5` async grammar mask on those 256 logits (`~2 µs`) to keep real sampling at `~250 tok/s`. Auto-fallback to full `18C SME INT8` only for exact PPL / `logprobs` / unconstrained high-`temp`.
- **`4K–48K` Context via Online Tiled FlashDecoding + Lazy Paged `FP8/Q8_0` KV:** Replace fixed `1024` score buffers with online tiled `(max, sum, out)` attention in `~128 KiB` constant VTCM + lazy paged `FP8/Q8_0` KV blocks (halves `48K` KV RAM & bandwidth; opens clean path to Block-Summary & Adreno `21 MiB GMEM` tiering next).

## 5. Anti-Bloat & Verification Gates
- **Delete dead experimental modes** once a winner is verified (e.g., keep only exact `INT8 SME` + fast `sketch` in LM-head; remove superseded modes).
- **Mandatory release gates:** Matched PPL vs `llama.cpp`, `PF_CHECK` cosine/argmax parity, 5-run repeatability (`<5%` variance, zero `cpu0` spin stalls), and thermals `<75 °C` NPU / `<85 °C` CPU.
