# Safety & credits

Before you wake Hexagon, check the session count and temperature limits. The measurements below come from the project’s device runs. Model choice, context length and cooling affect your results.

## Golden hardware safety rules

<div class="warnings">
<strong class="ward">Dragon ward · Hardware safety</strong>
<section><h3>Stop gracefully</h3><p>Never use <code>kill -9</code> on a live CDSP client. SIGKILL prevents cleanup and can crash the unsigned DSP protection domain or leak SMMU mappings. Use <kbd>Ctrl+C</kbd> or <code>SIGTERM</code> and wait for exit.</p></section>
<section><h3>Keep FastRPC loaded</h3><p>Never run <code>rmmod fastrpc</code>. On the X2 Elite running Linux 7.3, unloading the driver can leave <code>remoteproc1</code> and audio unavailable until a full reboot.</p></section>
<section><h3>One CDSP session at a time</h3><p>Stop the server before starting another NPU process. To serve several clients, use <code>--cc N</code> within one process. Leave Adreno on <code>simple_ondemand</code>.</p></section>
<section><h3>Watch all three temperatures</h3><p>Keep the <strong>NPU &lt; 75 °C</strong>, <strong>GPU &lt; 68 °C</strong> and <strong>CPU &lt; 85 °C</strong>. Stop gracefully and let the machine cool if a reading reaches its limit.</p></section>
</div>

## Benchmarks

The laptop is an ASUS Zenbook A16 with a Snapdragon X2 Elite Extreme (`X2E-96-100`), 48 GB LPDDR5X and Linux 7.3. The tablet runs stock Android 17. The CPU reference is llama.cpp with `-t 12` on the same laptop. Host resident memory (RSS) and NPU DMA-BUF allocations are separate.

### Continuous batching

Qwen3-8B ran with `--hxmf-hmx --kv q4`. The table shows the gains reported for each run and the average rate per stream. The single-row measurement is a reference for HMX decode. A four-client SSE trace averaged 3.83 rows per HMX step. The eight-row check had zero mismatches in 100 comparisons.

| Rows | Aggregate | Per stream | Reported gain |
| --- | ---: | ---: | ---: |
| 1 | 31.01 tok/s | 31.01 tok/s | 1.00× |
| `--cc 4` | 89.93 tok/s | 22.48 tok/s | 2.91× |
| `--cc 8` | 140.59 tok/s | 17.57 tok/s | 4.53× |

> **Throughput or latency?** Eight streams share the weight read, but each gets 17.57 tok/s instead of 22.48. For a single chat, use the [decode table](#decode).

### Decode

The single-stream columns use tokens per second. The 2-bit row changes the weight layout. The Q4_K_M row keeps the same quantization on both sides.

| Model and path | HexEngine | CPU | Gain |
| --- | ---: | ---: | ---: |
| Qwen3-8B · Q4_K_M | 35.1–36.1 | 26.1 | up to 1.38× |
| Qwen3-8B · `weight.c` 2-bit HMX | ≈44.1 | 26.1 | 1.69× |
| Qwen2.5-1.5B · Q4_K_M | 179–181 | 119.6 | up to 1.51× |
| Llama-3.2-1B · Q4_0 | 254.7 | 165.8 | 1.54× |
| Llama-3.2-1B · EAGLE-3 | 282.3 | 165.8 | 1.70× |
| Llama-3.2-1B · Suffix64 | 404.0 | 165.8 | 2.44× |

- Qwen3-8B Q4_K_M used 1.89–1.98 GiB warm host RSS, a 4.6× reduction from the C host. The 2-bit path saved 1.06 GiB of DSP weights, ran at 69 °C while active and reached 50.6 tok/s with Suffix64.
- Llama-3.2-1B on HVX reached 234.0 tok/s with `--cc 4`. The 404.0 result uses speculative decoding, where the model can accept several proposed tokens at once.

### Prefill

A 512-token prompt (`pp512`) measures how quickly the engine processes the input before generating a reply.

| Model | Prefill | vs. CPU |
| --- | ---: | ---: |
| Qwen3-8B | 708.7 tok/s | 4.28× |
| Qwen2.5-1.5B | 3,251 tok/s | 3.55× |
| Llama-3.2-1B | 5,155 tok/s | 3.15× |

With thermal limits active the 8B run delivered 516.5 tok/s. Keep that figure in mind for sustained use.

### Speech

Real-time factor (RT) divides audio duration by processing time. For example, Nano transcribed an 8.77-second Arabic clip in 47.6 ms through `POST /v1/audio/transcriptions`.

| Cohere Transcribe | Arabic · 8.77 s | English · 3.11 s | NPU |
| --- | ---: | ---: | ---: |
| Nano · 456M | 184.2× · 47.6 ms | 157.1× · 19.8 ms | 54 °C |
| v2 · 2B | 79.4× · 110.5 ms | 71.1× · 43.7 ms | 58 °C |

The v2 `weight.c` 2-bit layout saved 288 MiB while preserving the Arabic transcript on that sample.

### Long context and sparse models

| Device and workload | Result | Memory and temperature |
| --- | --- | --- |
| Adreno X2-90 · Qwen3-8B, 48K | 21.4 tok/s | 316 MiB host RSS · 63 °C GPU |
| Adreno X2-90 · Muse-Glimmer 30B | 7.0–9.3 tok/s | 66.1 MiB host RSS during streaming BF16 compilation |
| Hexagon v81 · Qwen3-8B, 48K | 29.3 tok/s | 1,944 MiB Q4_0 KV in 9 slabs · NPU ≤ 72 °C |
| Hexagon v81 · 16 experts, Top-2 | `min_cos = 0.999897` | 4 slabs · 19 µs DSP · 2 µs refill |
| Inkling-2-Mini · 12 GiB GGUF | 3,072 NVMe extents | 364 MiB pool limit · 17.4× smaller than all gate tensors · 0 B swap |

Both GPU runs used `--backend gpu` with zero CDSP sessions. [Follow the slab experiment](token-journey.html#expert-streaming) to see how the NVMe and DSP checks differ.

### OnePlus Pad 3

The unrooted SM8750P tablet ran a v79 DSP skeleton with six HVX workers. These are kernel checks. The Android NDK host CLI cross-build is still pending.

| Kernel | Passed | Throughput |
| --- | ---: | ---: |
| HVX | 100/100 | 99.77 GB/s |
| HMX | 100/100 | 20.48 TFLOP/s |

Peak NPU temperature was 28.4 °C. The checks reported zero errors across 6.72 million values.

## Standing on Giants

**[Blood](https://blood-lang.org/) · Kit and Anomaly.** Blood supplies linear ownership, capability isolation, derives and the official packages. HexEngine uses those tools to manage device lifetimes, compile models and serve requests. This site uses Blood’s Markdown renderer too.

**[llama.cpp](https://github.com/ggml-org/llama.cpp).** We use its GGUF format, quantization specifications (Q4_0, Q4_K, Q6_K and Q8_0) and perplexity protocol. Its CPU implementation gives readers a familiar reference. HexEngine packs those weights for Snapdragon and schedules the work.

**[inferrax](https://github.com/erfanzar/inferrax).** Its segmented LRU pool, route-only prefill planning and rolling prefix rollback inspired our design. We implemented these ideas in Blood for Hexagon DMA-BUFs and NVMe.

[Read the project’s results on GitHub](https://github.com/abdelkareemkobo/hexengine#live-silicon-breakthroughs).
