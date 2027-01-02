# HexEngine Blood - Verified Baselines & Milestone Scoreboard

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
| **Qwen3-8B `Q4_K_M`** Direct `.gguf` M4a JSON Schema (`prompt=json` / compact, `R=2304`) | - | **`24.39–28.04 tok/s`** (`1.0–1.22 tok/rd`, `forced_grammar=1`, valid JSON `{"city": "Paris"}`) | Real BPE vocab merges `{"` / `":`, while schema-forced skip fires cleanly on unmerged tokens & rolls back cleanly on whitespace |
| **Oryon Gen-3 (12P+6E) Scheduler** (`par_map_dynamic` vs `par_for_chunks_mut`) | - | **`0.1932 ms`** vs `0.2206 ms` (`40 × 256` chunks) | **`+14.1%` faster** work-stealing on heterogeneous 12P+6E cores (`hexnpu_blood bench-dyn`) |
| **Llama-3.2-1B** Direct `.gguf` M4c Zero-Copy Vocab + `HxmfV2` + `Q4_0` KV + LTO (`n=64`) | `1,197 MiB` RSS (M2) / `468.7 ms` cold | Warm HxmfV2 raw: **`94.1 ms`** (`113.5 ms` LZ4); Max RSS: **`262.3 MiB` (`0.26 GiB`)**; `M=1`: **`217.8 tok/s`** (`0.707 ms` LM); `Q4_0` KV: `17→9 MiB` (`216.0 tok/s`); EAGLE-3: **`280.5 tok/s`** (`56 °C`) | **`4.56×` lower RSS vs M2**, **`0/64` Oracle mismatches**, raw sketch beats LZ4 (`19.0` vs `33.3 ms`, `0.9%` compress ratio) |
| **Qwen3-8B `Q4_K_M`** Direct `.gguf` M4c Zero-Copy Vocab + `HxmfV2` + `Q4_0` KV + `--hxmf-mixed` + LTO (`auto R=3584`, `n=32`) | `4,677 MiB` RSS (M3) / `1,504 ms` cold | Warm HxmfV2 (18C parallel): **`356.5 ms`** (`4.22×` faster, arenas `195 ms`, costream `45 ms`); Warm Max RSS: **`1,936–2,028 MiB` (`1.89–1.98 GiB`)**; Cold RSS: **`2.81 GiB`**; LTO `M=1`: **`33.85–34.52 tok/s`** (`+9.4%` vs `30.94` std, `1.33 ms` LM); `Q4_0` KV: `76→40 MiB` (`33.57 tok/s`); `--hxmf-mixed`: `-161.5 MiB` DSP (`13→12` arenas, **`16/16` bit-exact** w/ `Q8_0` KV, **`0/32` Oracle mismatches**); `--hxmf-mixed --kv q4`: **`35.32 tok/s`** (`26.97 ms` DSP); `Suffix64 K=7` Code: **`46.72 tok/s`** (`1.98 GiB` RSS) | **Crushed `<= 3.0 GiB` RSS target by `1.1 GiB` (`-2.26 GiB` vs M3, `4.64×` vs C!)**, `0/32` Oracle mismatches; honest `M=1` ceiling is `~35.3–37.2 tok/s` (`3.12 GB / 116 GB/s = 26.9 ms` DSP floor on 4.6 bpw HVX; `>= 42 tok/s` needs M5a lower-bpw DSP `weight.n:2x`/`weight.c`) |
| **Llama-3.2-1B** Adreno X2-90 GPU (`--backend gpu`, `Q4_0`, `simple_ondemand`, `n=16–32`) | - | **`131.02 tok/s`** (`5.62 ms` GPU, `1.35 ms` LM, `240 MiB` RSS, `50 °C` GPU); w/ live Oracle: `94.21 tok/s` (`0/32` mismatches) | Pure-Blood `packages/hexnpu_gpu` (`0` CDSP sessions), bit-exact vs NPU |
| **Qwen3-8B `Q4_K_M`** Adreno X2-90 GPU (`--backend gpu --kv q4`, `4K` & **`48K` context**) | - | `4K` w/ Oracle: **`20.10 tok/s`** (`0/32` mismatches, `64 °C` GPU); **`48K` (`49,152`) ctx**: **`21.40 tok/s`** (`2.11 GiB` KV across `3` SSBOs, **`316 MiB` host RSS**, `63 °C` GPU); `Suffix64` code: **`23.07 tok/s`** active (`40.6%` acc) | Breaks Hexagon `3.75 GiB` VA wall cleanly on `34.91 GiB` UMA; bit-exact vs NPU |
| **Muse-Glimmer-1.5-30B** (`52L`, `39× SWA-2048 + 13× NoPE`, `V=202K`, Adreno X2-90) | `7.0–9.3 tok/s` (`13.18 GiB` Q4_0, Python compile `368 MiB` RSS) | Streaming pure-Blood BF16 `.safetensors` compile (`4L` + `202K` vocab): **`66.08 MiB` peak RSS** (`14.37 s`, `0` Python); full `52L` Adreno: **`~7.45 tok/s`** active (`129.0 ms` GPU + `5.16 ms` sketch LM; `6.80 tok/s` w/ live Oracle **`0/16` mismatches** on `202K` vocab, `54.5 tok/s` GPU `pp214`, `10.05 tok/s` GPU `Suffix64` verify, `62–66 °C` GPU, `1.65 GiB` RSS, `44 ms` HF `tokenizer.json` load) | Coherent `"The capital of France is Paris."`, `0` CDSP sessions, `ThermalWrap` verified live |
| **Sparse MoE (`HEX3` + `OP_ROUTER_TOPK` + `OP_EXPERT_FFN`)** Live Hexagon v81 (`4E Top-2`, `D=128`, `Q4_0`) | `9/9` synthetic MoE parity | **`M=1`: `45–53 µs` (`cos=0.999988`)** · **`M=4`: `34–36 µs` (`cos=0.999983`)** (`48–56 °C` NPU, `0` CDSP restarts) | Pure-Blood `HEX3` + typed `NpuOp.{RouterTopK,ExpertFfn}` verified live on `dsp/out/libhex2_skel.so` |
| **Cohere Transcribe ASR (`cohere_asr` v1, `48L` Conformer + `8L` Dec)** Live Hexagon v81 (`0` Python) | `7.4×–9.0×` RT (C host) | `Q4_0`: **`9.40× RT`** AR / **`10.47× RT`** EN (`45–47 °C`); **HMX `weight.n:2x`:** **`31.67× RT`** AR (`276.9 ms`, **`3.37×`** speedup, `61 °C` NPU, full tashkeel) | Pure-Blood WAV/Mel/Subsampling frontend (`hexnpu_ops.blood`) + direct GGUF→CDSP compiler (`16` self+cross KV slabs) |
| **Cohere Transcribe 2.0 Nano (`cohere_v2`, `24L` + `8L`, HMX `weight.n:2x` + `worker_bidir_attn` `QT=4`)** | `137.1×` AR / `135.6×` EN (Kobo Lab C99) | Arabic (`8.77 s`): **`184.18× RT`** (`47.62 ms`, `54 °C` NPU) · English (`3.11 s`): **`157.05× RT`** (`19.80 ms`) | Beats Kobo Lab C99 (`137.1×`), live `POST /v1/audio/transcriptions` verified |
| **Cohere Transcribe 2.0 2B (`cohere_v2`, `48L` + `8L`, HMX `weight.n:2x` + `worker_bidir_attn` `QT=3`)** | `23.1×` AR (Kobo Lab C99) | Arabic (`8.77 s`): **`79.41× RT`** (`110.45 ms`, `58 °C` NPU) · English (`3.11 s`): **`71.14× RT`** (`43.71 ms`); w/ `weight.c` 2-bit: `-288 MiB` (`1,024 → 736 MiB`, `5→3` arenas, exact Arabic parity) | **`3.44×` vs our own Kobo Lab v1 baseline (`23.1×`)** |
| **Blood-on-DSP Slice 1 (`experiments/blood-dsp/src/vm_core.blood`)** | C `hex2_vm.c` | `vm_core_v81.o` (`10,056 B`, `7` `loop0`, `0` HVX, `0` malloc/TLS) & `vm_core_v79.o` (`10,056 B`) + OnePlus Pad 3 `dsp/out/libhex2_skel_v79.so` (`522,800 B`) | **`1166/1166`** bit-exact parity on both `hexagon-sim --mv81` and `hexagon-sim --mv79`; 3-step VTCM fallback (`8M+HMX → 4M+HMX → 4M`) |
| **Host C code** | `13,303` LOC + `1,196` Py compiler | **`435` LOC** `oryon_isa.c` (`-4,060` LOC FastRPC C/SDK deleted = `-90.3%`; ZERO `libcdsprpc.so` link dep, ZERO `LD_LIBRARY_PATH`) + narrow Adreno Vulkan `dlopen` leaf | Pure-Blood `fastrpc_dyn.blood` (`dlopen` + QAIC marshaling), `0` lint, `0` dead defs, `hwkb audit --strict` clean |
| **Blood `0.0.25` Formal Verification + Sanitizers** (`main`, 2026-12-28) | C unit tests | **`344/344` native**, **`92/92` VM**, **`284/284` ASan + UBSan**, `0` lint, `0` dead defs | `requires`/`ensures` contracts in `arena_packer`/`batch_scheduler`, `pkg/verify` 84-state scheduler + 1,024-trial atomic JSON state proofs |
| **Omarchy `voice-npu` (Cohere Nano on Snapdragon X2, `omacom/omarchy-local-ai#362/#372/#373`)** | Whisper CPU | **`48 ms` median** (`2.6%` WER, `18 core-ms` CPU/s across 40 clips) | Merged upstream by `@dhh` as default Snapdragon X2 voice engine (`0.3.2-345` GHCR image) |
| **Windows 11 ARM64 + Resident Adreno GPU (`PR #9`, `PR #12`, QDC X2 Elite live)** | Linux-only | **`100.55 tok/s`** (`9.95 ms/tok`, `Llama-3.2-1B Q4_0`, Adreno X2-90 `dp4a`, `15.66 GiB` UMA) | `hexnpu.exe` + `hexengine.dll` + `--backend auto` NPU-to-GPU fallback + live HTTP `/v1/chat/completions` + `hexengine_studio.exe` D3D12 GUI |
| **Hexagon v73 / Snapdragon X1 (`X1E`/`X1P`, `PR #10`)** | `v81`/`v79` only | `X1P-42-100`: **`96.72 tok/s`** Llama-1B (`43 °C`), **`66.87 tok/s`** Qwen2.5-1.5B (`42 °C`) | Compile-time `#if` isolated (`0` binary impact on `v81`/`v79`), runtime `AT_HWCAP2` `wfet` + SME-to-NEON fallback, `v81`/`v79`/`v73` DSP builds verified |
| **Verification proofs** | `3,085` LOC C unit tests | **`344` native + `92` VM + `284` ASan/UBSan** pure-Blood `pkg/verify` + `pkg/gpu` `Gpu.Sim` proofs | Pure `caps: []` `hexnpu_ir` & `hexnpu_tok` (`slru_moe`, `safetensors`, `kld_audit`, `ThermalWrap`, MoE IR, HF `tokenizer.json`), `SimClock`, `MemFs`, multipart RFC 2046 & server proofs |
| **Qwen3.5-2B UD-Q4_K_XL** ([CyberZenSec’s #28](https://github.com/abdelkareemkobo/hexengine/pull/28), X2 Elite, 2027-01-01) | — | Warm NPU: **2,279 tok/s prefill, 83.4 tok/s decode**, 285 MiB peak host RSS, peak 66 °C. Adreno: **463 / 49.1 tok/s**, 771 MiB, peak 67.2 °C. | `power-saver`, CPUs 0–5, median of 3, 142 input / 24 output tokens. Includes thermal backoff. Greedy text matched llama.cpp CPU on 9/9 cases (3 prompts × 0.8B Q4_K_M, 0.8B and 2B UD-Q4_K_XL). |

Reproduce the Qwen3.5 run after warming the NPU cache:

```bash
prompt="Continue the list of integers, separated by commas, in strictly increasing order.
$(seq -s ', ' 1 34),"
for backend in npu gpu; do
    powerprofilesctl launch -p power-saver -- taskset -c 0-5 hexnpu run \
        Qwen3.5-2B-UD-Q4_K_XL.gguf --backend "$backend" --ctx 2048 --temp 0 --n 24 --prompt "$prompt"
done
```

---

### GPU and serving reliability checks on Snapdragon X2 Elite, 2027-01-01

Blood 0.0.30, Linux ARM64, Adreno X2-90, power-saver. The reference is the tested X1 compatibility branch at `e98a0b1`, identical to the tree merged in `2b476c1`. A 63-token prompt exercises two prefill chunks. These are correctness checks with one run per build and mode.

| Llama 3.2 1B Q4_0 | Peak host RSS, reference → candidate | Peak reported temperature, reference → candidate | Token IDs matching reference | Candidate oracle mismatches |
|---|---:|---:|---:|---:|
| Single-token decode | 679.3 → 679.8 MiB | 56 → 57 °C | 16/16 | 0/16 |
| Suffix64, three verification rounds | 677.9 → 679.3 MiB | 55 → 56 °C | 16/16 | 0/16 |

Run each release build with `MODEL` pointing to `Llama-3.2-1B-Instruct-Q4_0.gguf`.

```sh
prompt="Continue the sequence. $(for i in 1 2 3 4 5; do printf 'one two three four five six seven eight nine ten. '; done)one two three"
set -- run "$MODEL" "$prompt" --backend gpu --ctx 1024 --kv q4 --temp 0 --n 16 --verify-sketch
powerprofilesctl launch -p power-saver -- .blood/hexnpu "$@"
powerprofilesctl launch -p power-saver -- .blood/hexnpu "$@" --spec suffix64 --spec-k 5
```

### GPU prefix reuse on Snapdragon X2 Elite, 2027-01-01

On Adreno X2-90, a cache hit changes the number of tokens in the next GPU dispatch. The old kernels rounded their sums differently for one, eight and 32 tokens. Only 25 of 32 concurrent Llama replies matched their serial references in the original reproduction. The fix groups superblocks by index modulo four and sums them as `(0 + 1) + (2 + 3)` for every batch size. Q6_K combines both scaled integer sums before converting to FP32. Prefill still accepts 32 tokens at once and dispatches two 16-token tiles. Prefix selection, KV storage, GGUF, HEX2 and HXMF are unchanged.

Blood 0.0.30, Linux ARM64, temporary power-saver profile, `serve --backend gpu --ctx 4096 --kv q4 --no-model-switch`, temperature zero, streaming, 12 output tokens maximum. Each model ran with `--cc 1` and `--cc 4`, both with and without `--no-prefix-cache`. Compare text deltas, finish reason and usage with serial uncached responses from the same build. All eight servers released every slot and removed their state on shutdown.

| Model | References | Matches | Concurrent replies | Reused tokens | Peak sampled temperature |
|---|---:|---:|---:|---:|---:|
| Llama 3.2 1B Q4_0 | 14 | 186/186 | 64 | 1,579 | 60.2 °C |
| Qwen 2.5 1.5B Q4_K_M | 4 | 60/60 | 36 | 1,902 | 62.9 °C |

`gpu/test_vk_ops.c` compares every batched output bit with single-token decode across 14 batch sizes, all five formats, and both full and uneven groups of superblocks. These tests require Vulkan hardware. Run from the repository root, with `HOME` unset for the unit suite to skip optional model benchmarks.

```sh
cc -O2 -std=gnu11 -Iinclude -Ihost -Igpu gpu/test_vk_ops.c gpu/hex2_vk.c host/hex2_ref_vm.c -ldl -lm -o /tmp/hex2-test-vk
powerprofilesctl launch -p power-saver -- env -u HOME /tmp/hex2-test-vk
```

Compared with `ed55215`, both 63-token prompt commands above matched all 16 output IDs and reported zero oracle mismatches. The two candidate runs peaked at 679.9 and 677.3 MiB RSS and 61 °C. Other greedy answers can change across builds because rounding changed.

The following changes in GPU time are medians of 60 paired samples per size and model. A measurement build alternated the two shader sets in one Vulkan session on the same input. It used three runs of 24 pairs, discarded four warmups per run and kept the device governor unchanged. Negative values mean less time. Peak sampled temperature was 69.9 °C.

| Model | 1 token | 4 | 8 | 16 | 24 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| Llama | +0.01% | +1.11% | +0.87% | −0.11% | −14.87% | +1.11% |
| Qwen | −0.22% | +1.20% | +1.65% | +0.97% | −15.07% | −10.67% |

Separate release processes gave mixed HTTP results. Median time for one streamed token with caching off fell from 96.00 to 86.90 ms for Llama (124 input tokens) and 153.27 to 138.29 ms for Qwen (122 tokens), with 16 measured requests per build and model. For exact hits, Llama went from 18.02 to 17.41 ms and Qwen from 15.19 to 17.29 ms across 48 requests each. A second Qwen run was also slower on hits, while restricting both builds to CPUs 6–11 reversed that result. Production scheduling and thermal controls are unchanged. Treat consistent end-to-end performance as an open check.

### GGUF unpacking on Snapdragon X2 Elite, 2027-01-01

Bounded slices let the compiler vectorize unpacking without a separate native kernel. Each Q6_K group shares one signed scale. The original comparison used `e98a0b1` as A and the new unpacker as B, Blood 0.0.30 (`--release --opt 3 --lto thin`), the same v81 library and `power-saver`. Order: A B B A B A A B per model. Run twice per pair with a fresh `XDG_CACHE_HOME` and warm OS file cache:

```sh
hexnpu run "$GGUF" "What is two plus two? Answer with one number." --n 10 --backend npu --kv q4 --ctx 1024 --temp 0 --recipe tuned
```

| GGUF | Median cold startup A → B (ms) | Median HXMF hit A → B (ms) | Median cold host peak RSS A → B (MiB) | RSS / GGUF A → B |
|---|---:|---:|---:|---:|
| Llama-3.2-1B-Instruct-Q4_0 | 1286 → 1270 | 108 → 106 | 406 → 406 | 0.55 → 0.55 |
| qwen2.5-1.5b-instruct-q4_k_m | 1455 → 1424 | 122 → 121 | 364 → 363 | 0.34 → 0.34 |
| LFM3-1.7B-QAD-Q4_0 | 1613 → 1584 | 129 → 128 | 406 → 407 | 0.41 → 0.41 |

All 48 runs reproduced the baseline text per model, including Qwen’s incorrect arithmetic answer. Cache files matched byte for byte in the first A/B pair for each model. Four samples per build show a small cold-load improvement on these inputs. Warm ranges overlap. This does not establish a decode speedup.

## 2. Milestone Scoreboard & Hard Pass/Fail Gates

### ✅ M0 - Blood Host Core & Architecture Foundation (DONE)
- [x] `linear struct` hardware pipeline (`CdspSession`, `MappedArena`, `MappedHex2`, `ActiveCdspSlot`, `SoCWorkerPool`)
- [x] Single-source `@derive(abi.C, abi.Wgsl)` actually `#include`d by `fastrpc_shim.c`
- [x] Pure `needs {}` `preflight` + typed `NpuOp` IR verifier + composable `service`/`layer` + `Channel<TokenEvent>`
- [x] **Gate passed:** `234.4 tok/s` (`0` abstraction tax), `0` lint, `14/14` proofs.

### ✅ M1 + M2 - Direct `.gguf → NPU` Multi-Model Core + M2 Polish (DONE)
- [x] `MADV_DONTNEED` page-cache drop + `ArmOryonIsa` leaves (`hwkb audit --strict` clean)
- [x] Pure Blood direct `.gguf → NPU` compiler (`Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`) deleting Python `hex2_compile.py`
- [x] **Gate passed:** `Llama-3.2-1B` (`237.3 tok/s`, `0/64` mismatches) AND `Qwen3-8B Q4_K_M` (`32.0–32.3 tok/s`, `4,677 MiB` RSS vs C's `8,980 MiB`, `0/32` mismatches, `54 °C`), `17/17` proofs, `0` lint.
- [x] **M2 Polish:**
  - [x] Tuned `preflight` auto-`R` heuristic (`30%` throughput-optimal first → auto `R=3584` on `Qwen3-8B` → `32.0 tok/s`).
  - [x] Ran thermally-fair paired `Llama-1B` & `Qwen3-8B` vs `v0.3` C (`host/hex2_main`) under identical `performance` profile (`<55 °C`) and recorded exact numbers in Section 1.
  - [x] Deleted unused `c_src/hex2_format.h` (`392` LOC dead leftover).

### ✅ M3 - Daily-Driver Usability, Diagnostics & Harness Interop (DONE)
- [x] **Native GGUF BPE Tokenizer + Chat Templates + Stop Tokens + JSON Schema Constrained Decoding** ([src/tokenizer.blood](src/tokenizer.blood)): reads GPT-2 BPE vocab/merges/special tokens directly from `.gguf` (`Llama-3` & `Qwen3` ChatML templates, `<|eot_id|>`/`<|im_end|>` stops, bit-exact Llama-3 `[128000,791,6864,315,9822,374]`), plus pure-Blood RFC 8259 JSON Schema masking (`GrammarMaskSamplerLayer`) verified against adversarial logits.
- [x] **Built-In `hexnpu diagnose`** ([src/diagnose.blood](src/diagnose.blood)): `OracleGateLayer` parity + NaN/Inf/outlier (`>60k`) audit + `19.2 MHz` QTimer hardware breakdown + live NPU thermal zones + bottleneck recommendation - caught an unsorted top-K argmax bug on first run; verified **`0/16` mismatches, `0` NaNs, `128.3 GB/s` (1B, `62 °C`) & `121.6 GB/s` (8B, `61 °C`)**.
- [x] **`pkg/http` Local Server (`--serve`) + `pkg/trie` Prefix KV + 6s Idle CDSP Release/Resume** ([src/server.blood](src/server.blood)): OpenAI `/v1/chat/completions` (live token-by-token SSE, multi-turn `RadixMap` prefix hits `3/4` reusing `30` tokens, `response_format` JSON Schema + `tools`) and Anthropic `/v1/messages` SSE; verified 6s idle CDSP release (`cdsp_active: false`, `idle_releases: 1`) and transparent resume (`idle_resumes: 1`) via `ActiveCdspSlot`.
- [x] **C-ABI Harness Library (`libhexengine.so` + `generated/hexengine.h`)** ([src/capi.blood](src/capi.blood), [tests/capi_smoke.c](tests/capi_smoke.c)): `blood build hexnpu.hexengine_abi_version --emit cdylib --emit-header generated/hexengine.h -o libhexengine.so` (`733 KB`), verified with `clang -std=c11 -Wall -Wextra -Werror` running live preflight, tokenize/detokenize, JSON Schema check, and live Hexagon v81 generation.
- [x] **M3 Final Audit Hardening (8 P0s + 4 P1s):** Flight ownership `(request_id, conn_id)` + `429` busy guard preventing cross-request KV corruption & mismatched `on_close` teardown; clear `active_kv_tokens` on partial prefill failure + fixed `compute_reusable_prefix` trie gate + bounded/idle-cleared `prefix_trie`; real RFC 3629 lossy UTF-8 (`U+FFFD`) + per-flight `pending_utf8` streaming for split multi-byte Arabic/CJK/emoji; process-wide atomic `ProcessCdspGuard` (`-EBUSY`) in C-ABI; strict GGUF validation in `hexengine_preflight_gguf`; `-34` (`-ERANGE`) small-buffer contract + UTF-8 char-boundary truncation + EOS/EOT stops; RFC 8259 `\uXXXX`/exponents/unpropertied `required`/Complete stop priority in JSON Schema + `400` on malformed requests/schemas; injection-safe `tokenizer_encode_chat` (`allow_special=false` on user text); full Anthropic SSE lifecycle + tool_call name/arguments extraction; `diagnose` error propagation & chunked pure-NPU prefill; **`29/29` proofs green, `0` lint**.
- *(Optional zero-C follow-up parked for M4/M5: `pkg/fastrpc-blood` calling `/dev/fastrpc-cdsp` directly.)*

### ✅ Pre-M4 (M4.0) - 5-Package Capability Firewall, Typed Errors, Unified `EngineRunner` & `SimClock` (DONE)
- [x] **5-Member Capability-Sandboxed Workspace (`workspace.blood`)**: Split into 5 isolated Blood packages - pure `packages/hexnpu_ir` (`caps: []`, `test_caps: []`, ZERO FFI), pure `packages/hexnpu_tok` (`caps: []`, `test_caps: []`, ZERO FFI), hardware-isolated `packages/hexnpu_cdsp` (sole owner of `c_src/`, `FastrpcShim`, `ArmOryonIsa`), `packages/hexnpu_serve` (HTTP/SSE/CLI with ZERO `@export("hexengine_*")` symbols, verified via `nm -D`), and separate optional `packages/hexnpu_cabi` (`libhexengine.so` + `generated/hexengine.h`, `capi_smoke` `-Werror` PASS).
- [x] **Typed Per-Domain Error Enums (`packages/hexnpu_ir/src/errors.blood`)**: Replaced magic negative errno codes with `GgufError`, `SchemaError`, `SessionError`, `PrefillError`, and `SpecError` mapped cleanly to HTTP `400`/`429`/`503`.
- [x] **One Effect-Driven Core Loop (`EngineRunner`) + `SimClock` + `par_map_dynamic` Bench**: Collapsed `diagnose` (`-83 LOC`), `capi` (`-138 LOC`), and `server` (`-197 LOC`) onto unified `hexnpu_cdsp` core (`diagnose` runs via `generate_stream_with_stops` + `OracleGateLayer` + `HiddenAuditLmWrap` + `TelemetryStatsWrap` + `ComputeBackend.last_profile()`); proved 6s idle CDSP release/resume, `429` busy rejection, and cancellation in `< 1 ms` virtual time via `std.tasks.Tasks.Deterministic` + `std.tasks.SimClock`; verified `std.tasks.par_map_dynamic` beats `par_for_chunks_mut` by `+14.1%` (`0.1932 ms` vs `0.2206 ms`) on Oryon 12P+6E.
- [x] **M4.0 Gate passed:** `Llama-3.2-1B` **`242.79 tok/s`** (`>= 234`), `Qwen3-8B` **`34.11 tok/s`** auto-R / **`34.60 tok/s`** `R=3072` (`>= 33.4`), `diagnose` **`0/16`** mismatches (`146.25 GB/s` DRAM), `31/31` proofs PASS, `0` lint, `hwkb audit --strict` clean, `capi_smoke` `-Werror` PASS, `power-saver` restored.

### ✅ M4a - Unified `StepBatch(M)` on HMX Flat `M=4..64` Wall (DONE)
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

### ✅ M4c - `HxmfV2` Automatic Compiled Shader-Cache + Zero-Copy Memory Diet + `HEX2_KV_Q4_0` + `--hxmf-mixed` + LTO (DONE)
- [x] **Zero-Copy On-Demand `token_embd` & Exact FP32 Candidate Rerank (`packages/hexnpu_cdsp/src/gguf_compiler.blood`, `sketch_lm.blood`):**
  - Keeps `.gguf` mapped read-only inside linear `GgufVocabSource` (`MADV_DONTNEED` after compile/sketch) - dequantizes ONLY active `1..M` embedding rows (`8 KiB/tok`) and ONLY top-`K=256` LM-head candidate rows directly in FP32 SIMD (`f32x4.fma`), eliminating `~1.78 GiB` materialized `emb` + `b8` heap on `Qwen3-8B` (`b8=0 MiB, emb=0 MiB`).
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

### ✅ M4b - Pure-Blood Adreno X2-90 GPU Offload (`pkg/gpu` + `dp4acc` + `48K` Context) + `Muse-30B` Streaming Safetensors + Sparse MoE + `ThermalWrap` (DONE)
- [x] **Composable `ThermalWrap` (`packages/hexnpu_ir/src/thermal.blood` + `packages/hexnpu_cdsp/src/thermal_wrap.blood`):** Strictly monotonic thermal surfing (`Cool=0 ms < Surf=50..150 ms < Guard hyst=175 ms < Guard=250 ms`) wrapping ANY `ComputeBackend` with zero CDSP/GPU restarts, proven deterministically via `MemFs` + `SimClock` and fired live on both Hexagon v81 (`CPU=78 °C`) and Adreno X2-90 (`GPU=64–66 °C`).
- [x] **Pure-Blood Sparse MoE (`HEX3` + `OP_ROUTER_TOPK` + `OP_EXPERT_FFN`):** Typed `NpuOp.{RouterTopK,ExpertFfn}` + pure IR verifier bounds + byte-exact `Hex2ExtHdr` (128 B) & `Hex2ExpertLoc` (24 B) + live Hexagon v81 CDSP proof (`M=1` `45–53 µs` `cos=0.999988`, `M=4` `34–36 µs` `cos=0.999983`, `48–56 °C` NPU).
- [x] **Isolated 5th Workspace Package `packages/hexnpu_gpu` (`pkg/gpu` + `@derive(abi.C, abi.Wgsl)` + Zero-Spill Adreno `dp4acc`):**
  - `9/9` `pkg/gpu` `Gpu.Sim` + `verify.Model`/`verify.breaks` proofs (out-of-order fences, `LeaseTracker`, `FrameRing`, device-loss recovery, `<= 1 GiB` SSBO sharding, `48K` `Q4_0` KV, SWA-2048 ring).
  - Direct `.gguf → Adreno X2-90` (`--backend gpu`, statically CDSP-free): **`Llama-1B` `131.02 tok/s`** (`50 °C` GPU, `0/32` Oracle parity), **`Qwen3-8B` `48K` (`49,152`) context live at `21.40 tok/s`** (`2.11 GiB` KV across `3` SSBOs, **`316 MiB` host RSS**, `63 °C` GPU, bit-exact vs 4K and NPU!), and GPU `StepBatch(M)` `Suffix64` (`23.07 tok/s` active).
- [x] **Zero-Python Streaming BF16 `.safetensors` Compiler + HF `tokenizer.json` Loader (`Muse-Glimmer-1.5-30B` Live on Adreno X2-90):**
  - Direct 32-element BF16→Q4_0 streaming compiler hits **`66.08 MiB` peak compile RSS** (`4L` + full `202K` vocab, `0` Python); pure-Blood HF `tokenizer.json` loads `202,048` vocab + `439,802` merges (`ignore_merges: true`, `ChatTemplate.MuseGlimmer`) in **`44 ms`**.
  - Full 52-layer `Muse-Glimmer-1.5-30B` (`13.18 GiB` Q4_0 across `14` SSBOs, `39× SWA-2048 + 13× NoPE`) runs live on Adreno X2-90: **`~7.45 tok/s`** active (`6.80 tok/s` with live Oracle **`0/16` mismatches** on `202K` vocab, `54.5 tok/s` GPU `pp214`, `10.05 tok/s` GPU `Suffix64` verify, `62–66 °C` GPU, `1.65 GiB` RSS, decoded `"The capital of France is Paris."`).
- [x] **Independent M4b Audit Hardening (All 6 P0s + 5 P1s Closed):** NULL fn-ptr guards in `avk_destroy`/`destroy_vk_buf`; overflow-safe KV bounds & `l < n_layers` + `hdr.dim > 0` + `k % 64 == 0`; `max_id <= 2M` OOM cap + `ignore_merges` special-token guard; safetensors `data_offsets` exact-length/overflow + `../` shard path-traversal + `config.json` bounds; `compiled_vocab_from_hex2_map` overflow checks; `stop_ids` wired for Muse-Glimmer chat; zero-alloc `avk_last_gpu_ns` + removed duplicate `read_slot`; monotonic `ThermalWrap` backoff; single-pass parallel `lm_head` quant; `ExpertFfn.table_off` IR bounds check; **`46/46` VM proofs PASS, `0` lint, `0` dead defs, C23 `-Werror` clean, `host/` untouched, `power-saver` & `simple_ondemand` restored**.

### ✅ Shipped Platform & Serving Checkpoints (Dec 24-28, 2026)
- [x] **Blood `0.0.25` + Verification & Sanitizers (`PR #11`):** `requires`/`ensures` contracts, `pkg/verify` 84-state `batch_scheduler` conformance + 1,024-trial atomic JSON state proofs, `284/284` ASan & UBSan green on ARM64.
- [x] **Decoupled C-ABI (`packages/hexnpu_cabi`, `libhexengine.so` / `hexengine.dll` + `hexengine.h`):** Built and smoke-tested in CI (`clang -Werror`).
- [x] **Pre-run Model Safety & Hardware Fit (`hexnpu doctor` + `model_fit.blood`):** Shipped across X2 Elite (`v81`), 8 Elite (`v79`), and X1E/X1P (`v73`).
- [x] **Windows 11 ARM64 (`PR #9`) + Resident Adreno GPU Serving (`PR #12`):** `hexnpu.exe`, `hexengine.dll`, `--backend gpu`, `--backend auto` NPU-to-GPU fallback (`-2` / `0x80000406`), and live `backend` telemetry verified live on QDC X2 Elite (`100.55 tok/s`).
- [x] **Hexagon v73 / Snapdragon X1 (`X1E`/`X1P`, `PR #10`):** Compile-time `#if` isolated DSP `v73` support + runtime `AT_HWCAP2` `wfet` & SME-to-NEON fallback.
- [x] **Hexagon v79 / OnePlus Pad 3 Live Hardware Proof:** `100/100` HVX (`99.77 GB/s`) + `100/100` HMX (`20.48 TFLOPS`), `0` errors across `6.72M` values. *(Tier-2 Android NDK/APK & Windows Store packaging paused while Core leads.)*
- [x] **Upstream Omarchy Voice Integration:** `omacom/omarchy-local-ai#362/#372/#373` merged by `@dhh` (`48 ms` median Cohere Nano on Snapdragon X2). *(LLM PR #2 intentionally held until Core LLM optimization & broader model support mature.)*

---

### ⬜ Active Core Roadmap (80% Focus: Reference Linux Snapdragon X2 Elite)

*This section is the single living technical source of truth for open Core work (synced with Super Productivity `NEXT` tracks as of 2026-12-28).*

#### Track 1 — Core reliability and contract checks

- [x] Flight termination handles backend failures, KV capacity, grammar completion and ring resets. The flight model checks progress and catches the silent success and missed wake mutations.
- [x] The IR verifier checks opcode flags, slots, CPU export sites and target-specific formats. Regression tests reject undefined MatMul format zero on v73, v79, v81 and Adreno.
- [x] Prefill diagnostics accumulate all chunks with saturating counters.
- [x] Request handling preserves zero token IDs, resolves end-of-turn markers, supports token limits above 2,048 and falls back to the full vocabulary for grammar constraints.
- [x] GPU prefill, decode and batch verification reject short buffers before dispatch. Tests verify that rejected calls leave the step count and ring cursor unchanged.
- [x] Live four-request SSE tests check valid per-slot row order, including reuse after completion. A separate fixed-clock test admits all four streams before any pull and checks distinct KV bases across two four-row decode waves.
- [x] **GPU prefix-cache reproducibility.** Decode and prefill now combine four FP32 partial sums in the same order. X2 cache-on and cache-off checks passed for Llama and Qwen. See the GPU measurements in Section 1.
- [ ] **GPU performance follow-up.** Repeat sustained serving on X2 and verify the shader change on X1. Track thermal pauses separately from GPU dispatch time. Keep prefix reuse, batching and thermal safeguards enabled.

#### Track 2: Universal Smart GGUF Loader (`BlockContract` + Quant Bridge + SentencePiece + Split GGUF)
- [ ] **Declarative `BlockContract` (`caps: []`, `model_recipe.blood`, `model_fit.blood`):** replace the 3-arch whitelist (`llama`/`qwen2`/`qwen3`) with capability-driven routing (`NormKind`, `ActKind`, `WeightLayout`, `required_caps`) unlocking **Phi-3/4** (compile-time virtual row-slicing of fused `attn_qkv`/`ffn_up`, zero DSP edits), **Mistral**, **SmolLM/SmolLM2**, **DeepSeek-Distill**, and clean fail-closed `.FitsGpu` routing for **Gemma 2/3**.
- [ ] **Single quant bridge (`dequant_ggml_row_f32` + `ggml_block_spec`) & split GGUFs (`GgufArchive`):** support `Q5_K`, `Q5_0`, `Q3_K`, `IQ4_XS`, `IQ4_NL` (95%+ of HF/Unsloth `UD-*` GGUFs) + multi-file split GGUFs across `gguf_compiler.blood`, `costream.blood`, `gpu_runner.blood` (deleting ~240 LOC of duplicated GGUF loop), and `eagle3.blood`.
- [ ] **SentencePiece + 4 chat templates (`caps: []`, `packages/hexnpu_tok/src/tokenizer.blood`):** `tokenizer.ggml.model == "llama"`, `scores`, `▁` (U+2581), `<0xXX>` byte fallback, plus `Phi4`, `MistralInst`, `Gemma`, `CommandR` templates and stop IDs (`<end_of_turn>`, `<|end|>`).
- [ ] **Wave 2B (Backlog after Wave 2A):** Adreno GPU GeGLU shader for live Gemma 2/3, direct `MXFP4`/`NVFP4` safetensors ingestion, per-layer mixed KV (`128K-512K+` Muse-30B), looped `n_kv_slots` (`Nanbeige4.2-3B`), and `GPT-OSS-20B` (`attention_sink` + clamped SwiGLU).

#### Track 3: Reference X2 Elite LLM Speed Push (Zero DSP C Changes!)
*(Explicitly cut `weight.f8` from LLM decode: `M=1` runs on DRAM-bound HVX where 8-bit weights add `+1.28 GB/tok`, slowing `Qwen3-8B` from `35 -> ~26 tok/s` and exceeding `3.71 GiB` CDSP VA.)*
- [ ] **Kill per-token OS thread spawn in `--serve` (`engine_api.blood`):** replace `run_with_workers` per-token `scope { fork }` with a persistent `linear struct SoCWorkerPool` inside `ActiveServerEngine` + preallocated flight/tap buffers.
- [ ] **Kill `--cc > 1` `4 ms` tick bubble (`hexnpu_ir`, `server.blood`, `http_exchange.blood`):** pure `BatchDispatchPolicy` / `WaveTrigger` dispatching waves immediately (`SimClock` proven -> `~125 -> ~235 tok/s/stream` on `Llama-1B --cc 4`).
- [ ] **Wire `Qwen3-8B` `EAGLE-3` into `--serve` (`eagle3.blood`, `resident.blood`, `server.blood`, `preflight.blood`):** accept `Q4_K`/`Q8_0`/`F16` drafts via shared `dequant_ggml_row_f32`, kill per-step Vec allocs in `eagle3_step_one`, don't force `CoStream` when HMX Pure-NPU fits `3.71 GiB` VA -> `2x-3x` prose speedup on HMX flat `M=6` wall.
- [ ] **Promote pure `caps: []` `kld_audit.blood`** to gate existing 2-bit `weight.c` (`HmxUnslothC`) vs 4-bit `weight.n:2x` on live silicon (`<= 0.05` nats KLD).

#### Track 4: Backlog (Blood-on-DSP, `hexnpu bench`, Serving & M6 Graduation)
- [ ] **Link Blood-on-DSP `vm_core.blood` (`v81`/`v79`/`v73`)** into `dsp/CMakeLists.txt` (`1166/1166` bit-exact on `hexagon-sim`), Blood-native `hexnpu bench`, persistent `--prefix-cache` with `PrefixNamespace`, streaming `--stdin --stream` Cohere ASR, and **M6 Graduation** (tag `v0.3-c`, promote `experiments/blood-host/` to repo root as `HexEngine v0.4`).
- [ ] **Parked Future R&D (`HXMF-IR`):** executable graph IR, Base-3 ternary (`5 trits/byte = 1.60 bpw`), and in-VTCM Gaussian entropy/lattice decompression, strictly behind BF16 KLD + `19.2 MHz` QTimer falsification gates.

---

## 3. Anti-Bloat Rules & Explicit Skip List (Every PR / Commit)
1. **Measured wins only:** Any optimization that loses in paired runs (e.g., `LDXR`/`WFET` cache-line ping-pong) gets deleted immediately.
2. **Every change updates Section 1's table** with exact command, power profile, peak temp, RSS, and parity count.
3. **Explicit Skip List (Keep Core Lean):** Skip GLP v3/v4 activation-space steering in `dsp/hex2_vm.c`, multi-GPU TP/PP/EP collectives, >35B mHC/PLE giants that cannot fit UMA, Ouro learned early-exit gates, SM120 FP4 two-pass prefill kernels, online LoRA quantized weight-block refit, and building an in-engine REAP pruner (consume pre-pruned REAP GGUFs via `slru_moe.blood`).
4. **Tier-2 Platform Discipline:** Keep Windows ARM64, Hexagon `v73` (`X1E`/`X1P`), and Android `v79` cleanly isolated and tested, while 80% of engineering effort targets Core speed and broader models on reference Linux Snapdragon X2 Elite.
