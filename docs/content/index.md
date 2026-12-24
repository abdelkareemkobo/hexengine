<div class="forge">
<img class="banner" src="assets/hexengine-banner.png" width="1920" height="640" alt="HexEngine. On-device language and speech inference for Snapdragon.">
</div>

<div class="mission">
<div>
<h1>Awakening Snapdragon silicon in <em>Pure Blood</em></h1>
<a class="status" href="token-journey.html#idle-release">82.7 TOPS HMX · 0 W Idle · Pure Blood</a>
</div>
<a class="start" href="guide.html">Quick start <span aria-hidden="true">→</span></a>
</div>

## Dragon anatomy

<div class="anatomy">
<a class="anatomy-card heart" href="silicon.html#inside-vtcm">
<svg viewBox="0 0 52 52" aria-hidden="true"><path class="scale" d="M26 2 47 14v24L26 50 5 38V14z"/><path d="M10 26h10l4-9 5 17 4-8h9M13 22v-4l5-4h4l4 3 4-3h4l5 4v4M15 30l11 10 11-10"/></svg>
<span class="label">The heart</span><strong>Hexagon NPU</strong>
<span>82.7 TOPS HMX · 8 MiB VTCM<br>DMA64 · 8× HVX (v81), 6× (v79)</span></a>
<a class="anatomy-card mind" href="token-journey.html#expert-streaming">
<svg viewBox="0 0 52 52" aria-hidden="true"><path class="scale" d="M26 2 47 14v24L26 50 5 38V14z"/><path d="M18 17h16v18H18zM22 21h8v10h-8zM22 12v5m8-5v5m-8 18v5m8-5v5M12 22h6m-6 8h6m16-8h6m-6 8h6"/></svg>
<span class="label">The mind</span><strong>Oryon CPU</strong>
<span>18 ARMv9.2 cores · <span class="unit">512-bit SME</span><br>Control, sampling and SLRU refills</span></a>
<a class="anatomy-card wings" href="safety-and-credits.html#long-context-and-sparse-models">
<svg viewBox="0 0 52 52" aria-hidden="true"><path class="scale" d="M26 2 47 14v24L26 50 5 38V14z"/><path d="M26 39 19 28l-6-2-3-10 12 5 4 8 4-8 12-5-3 10-6 2zM15 22l5 2 3 5m14-7-5 2-3 5m-14 2 4 2 3 5m15-7-4 2-3 5"/></svg>
<span class="label">The wings</span><strong>Adreno GPU</strong>
<span>Vulkan dp4acc · <span class="unit">34.9 GiB unified</span><br>Overflow for 48K context and 30B models</span></a>
<a class="anatomy-card lifeblood" href="silicon.html#one-shared-memory-bus"><span class="label">The lifeblood</span><strong>152 GB/s LPDDR5X</strong><span>One memory bus shared by all three processors</span></a>
</div>

## Measured on silicon

<div class="strip">
<a class="metric" href="safety-and-credits.html#continuous-batching"><b>140.59 <small>tok/s</small></b><strong>Qwen3-8B</strong><span>HMX · --cc 8</span></a>
<a class="metric" href="safety-and-credits.html#decode"><b>404 <small>tok/s</small></b><strong>Llama-3.2-1B</strong><span>Suffix64</span></a>
<a class="metric" href="safety-and-credits.html#speech"><b>184.2× <small>RT</small></b><strong>Cohere Nano</strong><span>Arabic ASR</span></a>
<a class="metric" href="safety-and-credits.html#oneplus-pad-3"><b>20.48 <small>TFLOP/s</small></b><strong>OnePlus Pad 3</strong><span>v79 · HMX</span></a>
<a class="metric" href="token-journey.html#idle-release"><b>0 <small>W</small></b><strong>Idle NPU</strong><span>6 s CDSP release</span></a>
</div>

## Explore the docs

<!-- directory -->

## Core principles

1. **Give each unit the right job.** For local language and speech inference, Hexagon multiplies tiles while Oryon coordinates the work. When the last request ends, the server can release the NPU to save power.
2. **Read the model before writing the kernel.** Two versions of Cohere Transcribe put position information in different places. That changes what runs on the DSP, right down to which tensors we pack.
3. **Keep the core small and the boundaries clear.** Blood makes each device handle somebody’s responsibility. Apps such as HexEngine Studio only need an HTTP connection to use the engine.
4. **Give credit and measure fairly.** We use the same laptop and GGUF files for our llama.cpp CPU reference. When we change the precision, we say so. [See the measurements and credits](safety-and-credits.html#benchmarks).

HexEngine is evolving in public. Start with the [offline planner](guide.html#offline-planning) if you want to try the scheduler without Snapdragon hardware.
