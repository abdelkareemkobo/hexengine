# Life of a token

Ask “Why is the sky blue?” twice. Trace the first request through the heart of Hexagon, then see which work the second request can skip.

## From request to reply

<figure class="figure-card">
<div class="fighead"><b>Fig. 05</b> The token path <span>HTTP → NPU → SSE</span></div>
<svg class="diagram journey" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 351" preserveAspectRatio="xMinYMin meet" role="img" aria-labelledby="flow-title flow-desc">
<title id="flow-title">Nine steps from an HTTP request to zero-watt NPU idle</title>
<desc id="flow-desc">Parse a chat completion, tokenize, reuse a prefix, send the job through FastRPC, execute in VTCM, update KV, send events and retire the session after six idle seconds.</desc>
<defs><marker id="next-step" viewBox="0 0 8 8" markerWidth="5" markerHeight="5" refX="7" refY="4" orient="auto"><path class="gold" d="M0 0l8 4-8 4z"/></marker>
<path id="token-route" pathLength="100" d="M18 80H695q12 0 12 12v104q0 12-12 12H21q-12 0-12 12v104q0 12 12 12h681"/>
</defs>
<g class="canvas">
<g class="step a"><rect class="box ash" width="220" height="91" rx="8"/><text class="mono" x="14" y="31">01 · HTTP POST</text><text class="small" x="14" y="64">/v1/chat/completions</text></g>
<g class="step b"><rect class="box ash" width="220" height="91" rx="8"/><text class="mono" x="14" y="31">02 · Parse JSON</text><text x="14" y="64">std.json.Cursor</text></g>
<g class="step c"><rect class="box ash" width="220" height="91" rx="8"/><text class="mono" x="14" y="31">03 · BPE</text><text x="14" y="64">Text to token IDs</text></g>
<g class="step d"><rect class="box red" width="220" height="91" rx="8"/><text class="mono red" x="14" y="31">04 · Prefix KV</text><text x="14" y="64">RadixMap lookup</text></g>
<g class="step e"><rect class="box red" width="220" height="91" rx="8"/><text class="mono red" x="14" y="31">05 · FastRPC</text><text x="14" y="64">Mapped arenas</text></g>
<g class="step f"><rect class="chamber" width="220" height="91" rx="8"/><text class="mono red" x="14" y="31">06 · VTCM</text><text x="14" y="64">DMA64 · HMX · HVX</text></g>
<g class="step g"><rect class="box gold" width="220" height="91" rx="8"/><text class="mono gold" x="14" y="31">07 · KV update</text><text x="14" y="64">Q4_0 or Q8_0</text></g>
<g class="step h"><rect class="box gold" width="220" height="91" rx="8"/><text class="mono gold" x="14" y="31">08 · SSE stream</text><text class="small" x="14" y="64">&lt;think&gt; · &lt;tool_call&gt;</text></g>
<g class="step i"><rect class="box gold" width="220" height="91" rx="8"/><text class="mono gold" x="14" y="31">09 · Idle 6 s</text><text x="14" y="64">CDSP release · 0 W</text></g>
<g class="wide">
<use class="trace" href="#token-route"/>
<g class="wire gold" marker-end="url(#next-step)">
<path d="M224 80h22"/><path d="M472 80h22"/><path d="M707 95v31"/><path d="M496 208h-22"/><path d="M248 208h-22"/><path d="M9 223v31"/><path d="M224 336h22"/><path d="M472 336h22"/>
</g>
<use class="spark" href="#token-route"/>
</g>
<g class="compact">
<path class="trace" pathLength="100" d="M321 33v911"/>
<path class="wire gold" pathLength="100" d="M315 100l6 6 6-6m-12 110 6 6 6-6m-12 110 6 6 6-6m-12 110 6 6 6-6m-12 110 6 6 6-6m-12 110 6 6 6-6m-12 110 6 6 6-6m-12 110 6 6 6-6"/>
<path class="spark" pathLength="100" d="M321 33v911"/>
</g>
</g>
</svg>
<figcaption>Follow the pulse through one chat stream. Steps 6–8 repeat for each new token. The six-second idle timer starts after the last active request finishes.</figcaption>
</figure>

**Read the request.** `std.json.Cursor` walks the request fields. The tokenizer applies the chat template, then byte-pair encoding (BPE) turns the text into IDs. If the caller requests structured output, the sampler masks tokens that would break the RFC 8259 JSON grammar and supported schema constraints.

**Reuse the prefix.** A `RadixMap` finds a candidate prefix for a single stream. The host checks those token IDs against the actual resident keys and values. With concurrent requests, it compares the prompt against the tokens in its assigned slot. Even on an exact match, the last token runs again to produce fresh logits.

```text
resident    [17, 42, 90, 81]
new prompt  [17, 42, 90, 55, 12]
reuse        └── 3 IDs ─┘
prefill                   55, 12
```

**Run the suffix.** FastRPC opens the path to the compute DSP (CDSP). Mapped arenas let the DSP read a job without copying the whole model into each message. [Inside VTCM](silicon.html#inside-vtcm), the matrix and vector units process tiles while DMA brings in the next chunk.

**Stream the answer.** Each decode step updates the key/value (KV) cache. `Q4_0` saves space compared with `Q8_0`. The sampler picks the next token and the parser separates visible text from `<think>` and `<tool_call>` sections. OpenAI-compatible server-sent events (SSE) can carry `reasoning_content` and `tool_calls` as separate fields.

## Idle release

The default idle timeout is **6 seconds**. Once no request owns the device, the server can close the active engine, release `/dev/fastrpc-cdsp` and clear resident KV state. The measured **0 W** refers to the idle NPU. The HTTP process stays available, and a later request reopens the engine.

## Expert streaming

A mixture-of-experts (MoE) router selects a few experts at each layer. Inkling-2-Mini has 24 layers with 128 experts per layer. Top-8 routing needs eight of those experts for a token at each layer. That makes the active set much smaller than the 12 GiB file.

<figure class="figure-card">
<div class="fighead"><b>Fig. 06</b> Bounded SLRU slab pool <span>Inkling-2-Mini</span></div>
<svg class="diagram slabs" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 370" preserveAspectRatio="xMinYMin meet" role="img" aria-labelledby="pool-title pool-desc">
<title id="pool-title">Segmented least recently used expert storage</title>
<desc id="pool-desc">Index 3,072 gate extents. Fill cold slots on a miss and promote a reused expert on a decode hit. A separate DSP test checks that the updated table is visible to Hexagon.</desc>
<defs><pattern id="slab-slot" width="34" height="29" patternUnits="userSpaceOnUse"><rect x="2" y="1" width="28" height="26" rx="3" class="tile"/></pattern></defs>
<g class="canvas">
<g class="wide">
<path class="wire gold" pathLength="100" d="M173 96v51m-6-9 6 9 6-9M345 207h30m-9-6 9 6-9 6M173 263v44m375-44v44"/>
<path class="spark" pathLength="100" d="M173 96v51"/>
<path class="spark ember" pathLength="100" d="M345 207h30"/>
<path class="spark" pathLength="100" d="M548 263v44"/>
<text x="377" y="42" class="strong">364 MiB budget · 128 slabs</text><text x="377" y="72">17.4× smaller than the full gate set</text>
<rect class="tile" x="2" y="307" width="715" height="60" rx="8"/>
<text x="20" y="344" class="mono">Hex2ExpertLoc</text><text class="end" x="697" y="344">DSP L2 · dc_inv_range before lookup</text>
</g>
<g class="compact">
<path class="wire gold" pathLength="100" d="M175 96v42m-6-9 6 9 6-9M175 254v42m-6-9 6 9 6-9M175 413v41m-6-9 6 9 6-9"/>
<path class="spark" pathLength="100" d="M175 96v42"/>
<path class="spark ember" pathLength="100" d="M175 254v42"/>
<path class="spark" pathLength="100" d="M175 413v41"/>
<rect class="tile" x="2" y="455" width="346" height="82" rx="8"/>
<text x="19" y="488" class="mono">Hex2ExpertLoc</text><text x="19" y="516">DSP L2 · dc_inv_range</text>
</g>
<rect x="2" y="2" width="346" height="94" rx="8" class="box ash"/>
<text class="strong" x="19" y="36">NVMe · 12 GiB GGUF</text><text x="19" y="67">24L × 128E · 3,072 extents</text>
<g class="cold">
<rect width="343" height="115" rx="8" class="box red"/>
<text x="17" y="29" class="strong red">Probationary</text><text x="17" y="55">Miss → read extent into a slot</text>
<g transform="translate(16 70)"><rect width="307" height="30" fill="url(#slab-slot)"/><rect x="36" y="1" width="28" height="26" rx="3" class="red"/><rect x="104" y="1" width="28" height="26" rx="3" class="red"/></g>
</g>
<g class="hot">
<rect width="343" height="115" rx="8" class="box gold"/>
<text x="17" y="29" class="strong gold">Protected</text><text x="17" y="55">Decode hit → promote expert</text>
<g transform="translate(16 70)"><rect width="307" height="30" fill="url(#slab-slot)"/><rect x="2" y="1" width="28" height="26" rx="3" class="gold"/><rect x="36" y="1" width="28" height="26" rx="3" class="gold"/><rect x="70" y="1" width="28" height="26" rx="3" class="gold"/></g>
</g>
</g>
</svg>
<figcaption>Each slab has room for one expert. Crimson marks new arrivals. Gold marks experts protected by a decode hit. A burst of prefill reads can replace the crimson entries and leave the gold ones intact.</figcaption>
</figure>

**The storage test.** The host indexes 3,072 gate-tensor extents, each a byte range in the GGUF. It sorts misses by file offset and streams them from NVMe. With 128 slots and up to 64 protected, the pool budget was **364 MiB**, or **17.4× smaller** than keeping all the indexed gate tensors resident. This measures extent streaming, separate from full model generation.

**The eviction rule.** Segmented least recently used (SLRU) gives a new arrival a probationary slot. A decode hit can promote it. If the protected segment is full, its least recently used member moves back to probation. A prefill pass cannot evict a protected decode expert.

**The coherency test.** On v81 the host refills a DMA-BUF slab, cleans the changed memory and patches the expert location table. The DSP invalidates stale table entries in L2 with `dc_inv_range` before reading them. A separate 16-expert, Top-2 run in four slabs reached `min_cos = 0.999897` against the reference, with 19 µs DSP time and 2 µs refill time.

## Two speech architectures

Blood decodes WAV with `pkg/audio` and native FLAC with `pkg/flac`. Both paths feed the encoder 16 kHz mono audio. The two Cohere Transcribe families differ in how they represent the distance between frames.

| | v1 · `cohere_asr` | v2 · `cohere_v2` |
| --- | --- | --- |
| Position | Sinusoidal relative embeddings | Rotary position embeddings (RoPE) |
| Encoder work | Conformer attention and depthwise convolution | Bidirectional Transformer attention with rotated queries and keys, plus convolution |
| Compiler work | Fold batch normalization into the convolution | Prepare rotary tables and pack HMX weights for the v2 path |

The **2B v2** model transcribed the Arabic clip at **79.4× real time**. Using the 2-bit `weight.c` HMX layout reduced the DSP allocation from 1,024 MiB to 736 MiB, saving **288 MiB** with the same Arabic transcript. The [184.2× result](safety-and-credits.html#speech) belongs to the smaller Nano model.
