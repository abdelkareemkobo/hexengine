# Snapdragon X2 Elite

Hexagon is the dragon’s heart. It can feed eight streams from one weight read on the shared 152 GB/s bus.

<figure class="figure-card">
<div class="fighead"><b>Fig. 01</b> The dragon’s lifeblood <span>X2E-96-100</span></div>
<svg class="diagram die" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 377" preserveAspectRatio="xMinYMin meet" role="img" aria-labelledby="die-title die-desc">
<title id="die-title">Snapdragon X2 Elite shared memory map</title>
<desc id="die-desc">The Hexagon NPU contains vector and matrix engines, DMA and local SRAM. It shares a 152 GB/s memory bus with the Oryon CPU and Adreno GPU.</desc>
<defs>
<linearGradient id="memory"><stop stop-color="#591528"/><stop offset=".47" stop-color="#43131a"/><stop offset="1" stop-color="#50250b"/></linearGradient>
<linearGradient id="current"><stop stop-color="#ff4059"/><stop offset=".55" stop-color="#ff7436"/><stop offset="1" stop-color="#ffcd70"/></linearGradient>
<radialGradient id="hearth" cx=".4" cy=".2" r=".9"><stop stop-color="#662411"/><stop offset="1" stop-color="#250e19"/></radialGradient>
<pattern id="cells" width="9" height="9" patternUnits="userSpaceOnUse"><rect width="6" height="6" rx="1" fill="#ff6473"/></pattern>
<pattern id="cores" width="12" height="12" patternUnits="userSpaceOnUse"><rect x="1" y="1" width="9" height="9" rx="1.5" fill="#fb923c"/></pattern>
<pattern id="lanes" width="8" height="8" patternTransform="skewX(-22)" patternUnits="userSpaceOnUse"><path stroke="#c0a7ff" stroke-width="4" d="M2 0v8"/></pattern>
</defs>
<g class="canvas">
<g class="wide">
<path class="wire red" pathLength="300" d="M175 268v43m-6-43v43m12-43v43"/>
<path class="wire gold" pathLength="100" d="M385 64h-16v222h55v25"/>
<path class="wire lilac" pathLength="200" d="M550 268v43m6-43v43"/>
<path class="spark" pathLength="100" d="M175 311V268"/>
<path class="spark ember" pathLength="100" d="M385 64h-16v222h55v25"/>
<path class="spark" pathLength="100" d="M550 311V268"/>
</g>
<g class="npu">
<rect class="box red" x="2" y="2" width="346" height="266" rx="12"/>
<text x="20" y="34" class="heading">Hexagon v81</text><text x="330" y="34" class="tag red end">HEART · NPU</text>
<text x="20" y="58">Matrix tiles and vector operations</text>
<g transform="translate(18 76)">
<rect width="151" height="82" rx="6" class="tile"/><path class="wire red" pathLength="800" d="M14 13h36m-36 6h36m-36 6h36m-36 6h36M57 13h36m-36 6h36m-36 6h36m-36 6h36"/>
<text x="13" y="52" class="strong">8× HVX128</text><text class="small" x="13" y="71">Vector workers</text>
</g>
<g transform="translate(181 76)">
<rect width="151" height="82" rx="6" class="tile"/><rect x="9" y="9" width="73" height="26" fill="url(#cells)"/>
<text x="13" y="52" class="strong">HMX</text><text class="small" x="13" y="71">82.7 TOPS</text>
</g>
<g transform="translate(18 169)">
<rect width="151" height="82" rx="6" class="tile"/><path class="wire red" pathLength="100" d="M14 22h63m-9-8 9 8-9 8m-30-16 9 8-9 8m-15-16 9 8-9 8"/>
<text x="13" y="52" class="strong">DMA64</text><text class="small" x="13" y="71">Async transfers</text>
</g>
<g transform="translate(181 169)">
<rect width="151" height="82" rx="6" class="hearth"/><path class="wire gold" pathLength="100" d="M14 13h72v18H14zm9 0v18m9-18v18m9-18v18m9-18v18m9-18v18m9-18v18m9-18v18"/>
<text x="13" y="52" class="strong">8 MiB VTCM</text><text class="small" x="13" y="71">On-chip SRAM</text>
</g>
<path class="trace" pathLength="100" d="M103 191h92m72 0h38v-77l-6-6h-32"/>
<path class="spark" pathLength="100" d="M103 191h92"/>
<path class="spark ember" pathLength="100" d="M267 191h38v-77l-6-6h-32"/>
</g>
<g class="cpu">
<rect class="box gold" x="2" y="2" width="340" height="122" rx="12"/>
<text class="heading" x="20" y="35">Oryon Gen-3</text><text class="tag gold end" x="322" y="35">MIND · CPU</text>
<text class="strong" x="20" y="70">18 cores · 512-bit SME</text><text x="20" y="98">Control and sampling</text>
<rect x="252" y="60" width="72" height="36" fill="url(#cores)"/>
</g>
<g class="gpu">
<rect class="box lilac" x="2" y="2" width="340" height="122" rx="12"/>
<text class="heading" x="20" y="35">Adreno X2-90</text><text class="tag lilac end" x="322" y="35">WINGS · GPU</text>
<text class="strong" x="20" y="70">Vulkan dp4acc</text><text x="20" y="98">Long-context decode</text>
<path d="M264 58h61l-15 38h-61z" fill="url(#lanes)"/>
</g>
<g class="wide">
<rect class="bus" pathLength="100" x="2" y="311" rx="8" width="716" height="64"/>
<text x="25" y="350" class="strong">LPDDR5X</text><path class="artery" pathLength="100" d="M145 343h395m-10-8 10 8-10 8m-375-16-10 8 10 8"/>
<path class="spark" pathLength="100" d="M145 343h395"/>
<path class="spark ember" pathLength="100" d="M540 343H145"/>
<text x="694" y="350" class="heading gold end">152 GB/s</text>
</g>
<g class="compact">
<path class="wire gold" pathLength="100" d="M347 140h10v481h-24m24-259h-14m14 146h-14"/>
<path class="spark ember" pathLength="100" d="M343 621h14V140h-10"/>
<rect x="2" y="590" width="341" height="62" rx="8" class="bus" pathLength="100"/>
<text x="19" y="628" class="strong">LPDDR5X</text><text x="321" y="628" class="heading gold end">152 GB/s</text>
<path class="artery" pathLength="100" d="M118 621h84m-6-6 6 6-6 6m-72-12-6 6 6 6"/>
<path class="spark" pathLength="100" d="M118 621h84"/>
</g>
</g>
</svg>
<figcaption>DMA64 brings weights into the 8 MiB VTCM at the heart of Hexagon. HMX reuses them without another trip to LPDDR5X.</figcaption>
</figure>

## One shared memory bus

Imagine the NPU streaming weights while the GPU scans a second, equally large set. Both engines wait on DDR. Doubling the readers doesn’t double the bus. Oryon can instead prepare input, sample tokens or work on data already in cache while Hexagon consumes its tiles.

> **A useful split.** For long contexts, Adreno can own the whole decode loop. [The 48K run](safety-and-credits.html#long-context-and-sparse-models) used no CDSP sessions.

## One read, eight rows

In single-stream decode each step has one new token. Call the number of independent input rows `M`. With `M = 1`, moving 4.5 GiB of weights over a 152 GB/s bus takes about **32 ms** even at full bandwidth. The HMX matrix engine has little arithmetic to do for each byte it receives.

<figure class="figure-card">
<div class="fighead"><b>Fig. 02</b> Weight reuse <span>Qwen3-8B · HMX</span></div>
<svg class="diagram rows" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 274" preserveAspectRatio="xMinYMin meet" role="img" aria-labelledby="rows-title rows-desc">
<title id="rows-title">Arithmetic intensity and aggregate decode speed</title>
<desc id="rows-desc">One 4.5 GiB weight pass feeds one, four or eight rows. Measured aggregate throughput rises from 31.01 to 89.93 to 140.59 tokens per second.</desc>
<g class="canvas">
<g class="wide">
<text class="tag" x="4" y="18">INPUT ROWS</text><text class="tag" x="190" y="18">ONE DDR READ</text><text class="tag" x="383" y="18">TOTAL THROUGHPUT</text>
<path class="gridline" d="M383 32v34m0 47v34m0 47v34M483 32v34m0 47v34m0 47v34M583 32v34m0 47v34m0 47v34M683 32v34m0 47v34m0 47v34"/>
</g>
<g class="row1">
<text class="strong" x="4" y="30">M = 1</text><path class="wire ash" pathLength="100" d="M88 23h100"/>
<path class="spark ember" pathLength="100" d="M88 23h100"/>
<g class="read"><rect class="tile" width="158" height="48" rx="6"/><text class="center" x="79" y="30">4.5 GiB · ≈32 ms</text></g>
<g class="throughput"><rect class="ash" width="66" height="10" rx="3"/><text class="strong" y="37">31.01 tok/s</text><text class="end" x="318" y="37">1.00×</text></g>
</g>
<g class="row4">
<text class="strong" x="4" y="30">M = 4</text><path class="wire red" pathLength="400" d="M88 14h100m-100 6h100m-100 6h100m-100 6h100"/>
<path class="spark" pathLength="100" d="M88 20h100"/>
<g class="read"><rect class="tile" width="158" height="48" rx="6"/><text class="center" x="79" y="30">4.5 GiB · ≈32 ms</text></g>
<g class="throughput"><rect class="red" width="192" height="10" rx="3"/><text class="strong" y="37">89.93 tok/s</text><text class="red end" x="318" y="37">2.91×</text></g>
</g>
<g class="row8">
<text class="strong" x="4" y="30">M = 8</text><path class="wire gold" pathLength="800" d="M88 2h100m-100 6h100m-100 6h100m-100 6h100m-100 6h100m-100 6h100m-100 6h100m-100 6h100"/>
<path class="spark ember" pathLength="100" d="M88 32h100"/>
<g class="read"><rect class="tile" width="158" height="48" rx="6"/><text class="center" x="79" y="30">4.5 GiB · ≈32 ms</text></g>
<g class="throughput"><rect class="gold" width="300" height="10" rx="3"/><text class="strong" y="37">140.59 tok/s</text><text class="gold end" x="318" y="37">4.53×</text></g>
</g>
</g>
</svg>
<figcaption>Each strand represents a sequence sharing one weight read. The bars show total throughput across all streams. The 32 ms estimate covers weight transfer alone.</figcaption>
</figure>

The live `--cc 4` run reached **89.93 tok/s** (2.91×). With `--cc 8` the same tile serves eight sequences before eviction, reaching **140.59 tok/s** (4.53×). The scheduler still updates eight independent key/value caches and samples eight outputs. Each client gets 17.57 tok/s on average.

[Compare both batch sizes](safety-and-credits.html#continuous-batching) or [plan a trace offline](guide.html#offline-planning).

## Inside VTCM

An 8 MiB scratchpad cannot hold a 4.5 GiB model. It can hold the tiles needed for the next few operations. DMA64 moves the weights, HMX multiplies tiles and HVX applies scales and finishes the output.

<figure class="figure-card">
<div class="fighead"><b>Fig. 03</b> Ping-pong pipeline <span>8 MiB VTCM</span></div>
<svg class="diagram pipeline" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 266" preserveAspectRatio="xMinYMin meet" role="img" aria-labelledby="pipe-title pipe-desc">
<title id="pipe-title">Overlapping DMA64, HMX and HVX inside VTCM</title>
<desc id="pipe-desc">During the highlighted interval DMA loads N plus one, HMX multiplies N and HVX finishes N minus one. HMX writes one output buffer as HVX reads the other.</desc>
<g class="canvas">
<g class="wide">
<text class="tag" x="6" y="22">TIME →</text><text x="252" y="22" class="center">Previous</text><text x="440" y="22" class="center strong">Now</text><text x="628" y="22" class="center">Next</text>
<rect x="348" y="34" width="184" height="223" class="chamber" rx="10"/>
<path class="gridline" d="M160 34v222m186-222v222m188-222v222"/>
</g>
<g class="now">
<path class="trace wide" pathLength="200" d="M82 102v17m0 54v17"/><path class="spark wide" pathLength="100" d="M82 102v17"/>
<path class="spark wide ember" pathLength="100" d="M82 173v17"/>
<path class="trace compact" pathLength="200" d="M82 64v21m0 54v21"/><path class="spark compact" pathLength="100" d="M82 64v21"/>
<path class="spark compact ember" pathLength="100" d="M82 139v21"/>
</g>
<g class="dma">
<text class="strong red" x="6" y="22">DMA64</text><text x="6" y="44">Load weights</text>
<g class="wide"><text x="252" y="33" class="center">N</text><text x="628" y="33" class="center">N + 2</text></g>
<g class="now"><rect width="164" height="54" rx="6" class="box red"/><text class="center strong" x="82" y="34">N + 1</text></g>
</g>
<g class="hmx">
<text class="strong gold" x="6" y="22">HMX</text><text x="6" y="44">Multiply</text>
<g class="wide"><text x="252" y="33" class="center">N − 1</text><text x="628" y="33" class="center">N + 1</text></g>
<g class="now"><rect width="164" height="54" rx="6" class="box gold"/><text class="center strong" x="82" y="34">N → A</text></g>
</g>
<g class="hvx">
<text class="strong lilac" x="6" y="22">HVX</text><text x="6" y="44">Dequantize</text>
<g class="wide"><text x="252" y="33" class="center">N − 2</text><text x="628" y="33" class="center">N</text></g>
<g class="now"><rect width="164" height="54" rx="6" class="box lilac"/><text class="center strong" x="82" y="34">N − 1 ← B</text></g>
</g>
</g>
</svg>
<figcaption>One beat of the pipeline. DMA64 loads the next tile while HMX writes buffer A and the HVX epilogue reads B. On the next step the buffers swap roles.</figcaption>
</figure>

The weight ring and the two output buffers solve different problems. Three weight slots allow a new transfer while HVX still needs metadata from the previous chunk. Two output buffers let HMX start work before HVX finishes. Reuse a slot only after its last reader finishes.

## Two Hexagon generations

The DSP asks `qurt_hvx_get_units()` how many HVX workers to start. A hard-coded pool of eight would oversubscribe the tablet.

<div class="devices">
<section class="card"><span class="label">Hexagon v81 · Linux</span><h3>Snapdragon X2 Elite</h3><p>8× HVX workers. The VM checks for <code>HMX_LOCK4</code> at runtime and falls back to the standard HMX lock when necessary. It first requests an 8 MiB VTCM page.</p></section>
<section class="card"><span class="label">Hexagon v79 · Android 17</span><h3>OnePlus Pad 3</h3><p>6× HVX workers on <code>SM8750P</code>. The older shell uses <code>compute_resource_attr_init</code>. The skeleton links v79 <code>libgcc.a</code> statically for half-float conversion.</p></section>
</div>

On the tablet, HVX reached **99.77 GB/s**, HMX reached **20.48 TFLOP/s** and the NPU peaked at **28.4 °C**. The Blood loader includes an Android fallback at `/vendor/lib64/libcdsprpc.so`. [See the test scope](safety-and-credits.html#oneplus-pad-3) before planning an Android build.
