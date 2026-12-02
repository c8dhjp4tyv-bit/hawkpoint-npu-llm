# Performance Analysis

## Scope and Evidence

This document distinguishes **measured repository evidence** from static model
arithmetic. It does not present uninstrumented phase timings, processor peak
rates, cache behavior, or projected speedups as measurements.

The controlled-comparison protocol is defined in [BENCHMARKS.md](../BENCHMARKS.md).
Its cross-placement result table is intentionally empty until evidence is
collected on the release hardware.

## Measured Native Runtime Results (chunked layer graphs)

These values were measured with the chunked two-layer graphs, before the
decoder engine described below. They remain the reference for
`HAWKPOINT_ENGINE=0` and for the opt-in W8 decoder:

| Measurement | Reported result |
|---|---:|
| Cold compile/load | 7.82 s |
| Warm `decode_token` smoke test | 13.25 token/s (0.0755 s/token) |
| 32-token streaming chat | 15.93 token/s |
| Native 16-token W8 decode, latest 3-run median | 14.42 token/s |
| Corrected-loop session medians / best individual run | 14.42–19.99 / 20.20 token/s |
| Historical decoder-step median before accounting fix | 18.42 token/s |
| Native W8 TTFT, 35-token prompt | 1.47–1.62 s session medians |
| End-to-end TTFT for acceptance prompt | 2.56 s |
| Context window (row-split decoder engine) | 8192 tokens |
| Context window (chunked graphs, including W8) | 64 tokens |

For the 32-token streaming measurement, 15.93 token/s corresponds to about
63 ms/token. The native benchmark can now be run with
`HAWKPOINT_PROFILE=1` or `scripts/benchmark_native.py --profile`. It reports
host-side phase totals for embedding, RoPE LUT creation, NPU decoder dispatch,
CPU decoder/LM-head work, and the final normalization/head path. XRT/AIE internal cycle
attribution still requires a hardware trace, so these counters must not be
read as kernel-level timings.

The current native loop skips final normalization and the 49k-row LM head for
non-final prefill positions. It also stops without executing a discarded
successor step after `max_tokens` is reached. With the W8 accumulator reduced
by the AIE2 `reduce_add` intrinsic, the controlled 16-token run measured a
14.42–19.99 token/s medians across repeated three- and five-run sessions, with
a 20.20 token/s best individual run. The faster session measured about
2.11–2.20 seconds of total NPU decoder work, 0.08–0.11 seconds of CPU head work,
and 1.47 seconds median TTFT. The latest session measured 2.32–2.40 seconds NPU,
0.12–0.14 seconds CPU head, and 1.56 seconds median TTFT. This range is reported
explicitly because temperature/load sensitivity is material. All runs produced
the same greedy token IDs.

The older loop produced an 18.42 token/s best isolated median but executed and
timed one discarded successor step. That number remains useful as historical
decoder-step evidence, but is not directly comparable with the corrected
end-to-end loop. Results also vary with device temperature and system load.
Two-layer chunks are the largest reliable persistent graph for this design on
the validated Phoenix firmware; larger compile-time layer counts time out. The
50–75 token/s request was unmet with these graphs; the decoder engine below
meets it by changing the dataflow rather than the chunk size.
The W8 result is an accuracy/performance trade-off; the release acceptance gate
continues to use the default BF16 decoder.

## Row-Split Decoder Engine (SmolLM)

All numbers in this section were measured on the same Hawk Point system
(`RyzenAI-npu1`, NPU firmware 1.5.5.391, amdxdna from Linux 7.3.0-rc4,
MLIR-AIE `57d7494e99c`, llvm-aie `21.0.0.2026072001`). NPU times are the XRT
submit-to-completion times reported by the IRON runtime.

### Where the chunked decoder spent its time

Per decoded SmolLM2 token, the chunked layer graphs issued 15 two-layer
dispatches:

| Per token | BF16 | W8 |
|---|---:|---:|
| NPU time per two-layer dispatch | 2.72 ms | 2.43 ms |
| Host time per dispatch outside XRT | 0.24 ms | 0.24 ms |
| Decoder total | 46.4 ms | 42.1 ms |
| Everything else (CPU LM head, sampling) | 6.3 ms | 6.3 ms |
| Decode rate | 19.0 token/s | 20.7 token/s |

A BF16 layer streams about 7.1 MB of weights, so 1.36 ms per layer is about
5.2 GB/s. W8 halves the bytes but barely changes the time, so the W8 path is
limited by its dequantizing GEMV rather than by memory.

### DDR-to-core streaming bandwidth

A synthetic design streams 32 MiB of 8 KiB blocks from DDR into compute-tile
ObjectFifos that only acquire and release them:

| Parallel shim streams | Bandwidth |
|---|---:|
| 1 | 6.8 GB/s |
| 2 | 13.1 GB/s |
| 4 (one per column) | 22.4 GB/s |
| 8 (two per column) | 32.5 GB/s |

A near-empty dispatch costs about 0.14 ms of NPU time and 0.38 ms of wall
time. The chunked decoder's graphs feed each projection from one stream and
run their stages one after another, so they use roughly one stream at a time;
at 8 streams the 212 MB of BF16 weights per token would take about 7 ms.

### Engine design

![SmolLM2 135M Single-Dispatch Decoder Engine Dataflow](images/smollm_engine_dataflow.svg)

`designs/engine.py` runs all 30 decoder layers and the final RMSNorm in one
dispatch. Six GEMV tiles each read their own weight stream and own a fixed
slice of the output rows of *every* projection (160 qkv, 96 o_proj, 256
gate/up, and 96 down_proj rows), so all six streams are busy in every phase
of the layer. A MemTile joins their result slices and hands them to a hub
tile, which runs RoPE and attention and broadcasts each combined vector back.
Every GEMV tile keeps its own copy of the residual stream, so the hidden
state never leaves the array between layers. The hub reads each layer's K/V
cache from DDR and returns only the new key and value rows, which the host
appends.

The projections, RMSNorms, RoPE, residual adds, and SwiGLU use the same BF16
arithmetic as the chunked graphs, and the final RMSNorm matches
`kernels/rmsnorm_bf16.cc` bit for bit. With the chunked path's attention the
engine reproduced its hidden states bit for bit at all 40 compared positions
and its logits exactly on four prompts.

### Attention was scalar soft-float

The AIE2 scalar unit has no floating-point hardware, so every scalar `float`
operation in the chunked attention kernel is a library call. With every
other stage unchanged, attention made one engine dispatch grow with the
position:

| Position | Scalar softmax | Vector softmax |
|---:|---:|---:|
| 0 | 8.24 ms | 7.59 ms |
| 20 | 10.74 ms | 7.93 ms |
| 50 | 15.64 ms | 8.74 ms |
| 63 | 17.09 ms | 8.86 ms |

The engine's softmax now runs 16 positions at a time on the vector unit: the
score offset is taken in FP32, the exponential comes from the BF16 lookup
tables in `lut_based_ops`, and the weights are normalized once instead of per
output chunk. Its results are no longer bit-identical to the chunked path.
Teacher-forced on 377 positions of CPU-reference greedy output across six
prompts, the engine agreed with the CPU BF16 reference at 338 positions and
the chunked path at 335; both missed the same seven positions whose
reference top-1 margin was at least 0.5 logits.
`npu_llm/tests/validate_engine_npu.py` repeats this check.

### A compiler hang, and how the kernels avoid it

With llvm-aie `21.0.0.2026072001`, a plain 16-lane copy loop between two
`__restrict` buffers compiles at `-O2` into a software-pipelined
zero-overhead loop. In some links it hangs the core: a single-tile design
that only copies 576 values from an ObjectFifo buffer into a local buffer
times out every time. The identical machine code at another program address
runs correctly (the chunked decoder's `layer_copy576`), and the same loop
compiled at `-O1`, without `__restrict`, with 32-lane vectors, or fully
unrolled does not hang. The engine kernels therefore fully unroll every
fixed-length copy and elementwise loop, so no such hardware loop is emitted.

### Measured result

`scripts/benchmark_native.py`, 16 tokens after a 35-token prompt, five runs:

| | Chunked graphs | Engine |
|---|---:|---:|
| Median decode rate | 17.1 token/s | 74.6 token/s |
| Individual runs | 16.2–17.3 token/s | 73.2–75.8 token/s |
| TTFT | 1.71–1.81 s | 0.28–0.29 s |
| NPU time per token | about 50 ms | 7.6–8.9 ms |

The remaining per-token cost is about 10 ms of NPU time and about 5 ms of CPU
LM head (a 49152 x 576 FP32 matrix-vector product) at a 35-token prompt; the
NPU time grows with the streamed context window (see below). A quick soak of 100
completions and a 100-switch model-switch stress test through the API ran
without NPU errors.

## Qwen2.5 0.5B Decoder Engine

![Qwen2.5 0.5B Single-Dispatch Decoder Engine Dataflow](images/qwen_engine_dataflow.svg)

`designs/qwen_engine.py` applies the same dataflow to Qwen2.5 0.5B (hidden
896, MLP 4864, 14 query heads over 2 KV heads, qkv bias). Its dimensions do
not divide by six, so the GEMV tiles own uneven row ranges (152/148 o_proj
and down_proj rows, 816/800 MLP rows, 192 qkv rows each), and the down
projection is streamed in 896-column chunks that line up with the tiles'
MLP slices. After the last layer every tile applies the final RMSNorm and
computes its share of the 151,936 LM-head rows, streaming FP32 logits to DDR.
Prefill positions whose logits are discarded use a variant of the design that
stops after the last layer.

### Why the chunked Qwen graphs were slow

The chunked Qwen kernel (`kernels/qwen_decoder_layer_bf16.cc`) sums each
projection row's 128 accumulator lanes, and computes RMSNorm, RoPE, softmax,
and SiLU, in scalar `float` code. On the AIE2 scalar unit every such operation
is a soft-float call. Profiled per token: 590 ms of NPU decoder time and
24 ms of CPU LM head.

### Matching the CPU reference

The Qwen release gate requires the CPU BF16 reference's 32 greedy tokens
exactly, and the smallest top-1 margin along that sequence is 0.068 logits.
The engine's kernels therefore follow the reference's FP32 arithmetic on the
vector unit. The vector unit adds and compares FP32 but multiplies only BF16,
so `kernels/fp32_emulation.h` splits FP32 values into three BF16 parts whose
products are exact, and rounds to BF16 with integer operations. Measured on
the NPU against NumPy, products are within 1 ulp, `exp` within 4 ulp, and the
reciprocal within 3 ulp. RMSNorm, the projections, SiLU, the residual adds,
and the qkv bias reproduce the CPU reference bit for bit on the tested
inputs; attention differs in the last bits, from the exponential and the
summation order. The gate passes 32/32.

### Measured result

`scripts/benchmark_native.py`, 16 tokens after a 40-token prompt:

| | Chunked graphs | Engine |
|---|---:|---:|
| Median decode rate | 1.39 token/s | 28.83 token/s |
| TTFT | 25.1 s | 1.01–1.03 s |
| Peak host RAM | 1.71 GiB | 1.28 GiB |

One decode dispatch takes 32–36 ms of NPU time and one prefill dispatch
without the LM head about 24 ms. A token reads about 1 GB of BF16 weights
(739 MB of layers and 272 MB of LM head), so this is close to the measured
streaming limit.

### Two more toolchain constraints

* Each AIE2 core has 16 KB of program memory. The Qwen GEMV tiles' program is
  about 15.9–16.2 KB, so the hub's attention kernels live in a separate
  object file, the FP32 helpers stay rolled, and `exp` and the reciprocal are
  out of line.
* With llvm-aie `21.0.0.2026072001`, an out-of-line helper that takes two FP32
  vectors by value returns wrong results; those helpers stay inline.

## Streaming an 8192-Token Context

Both engines keep the K/V cache in DDR and stream it to the hub tile, one
128-token slice at a time, because a whole head's cache stops fitting in tile
memory after a few hundred positions. The hub only ever holds one slice plus
the softmax bookkeeping (a running maximum, the summed exponentials, 16
partial sums per query head, and one slice of weights), so the slice size and
the context are independent of the tile data memory.

Attention needs three passes over the keys: the maximum, the sum of the
exponentials, and the weighted values. Two DMA input channels per tile cannot
hold "keys of pass 1", "keys of pass 2" and "key/value pairs" open at the
same time, so each (layer, KV head) slice is streamed as four objects and the
whole cache is one contiguous walk: two copies of the keys, then key/value
pairs. The host writes every new key into both copies, which costs 360 MiB of
cache for 8192 positions: `4 × 8192 × 3 KV heads × 64 dim` BF16 per layer
(4 × 8192 × 192 × 2 bytes = 12.6 MB) over 30 layers.

Because the stream layout is fixed when the graph is compiled, the window is
dispatched in steps of 128, 512, 2048 and 8192 tokens: the host reallocates
the cache buffer at each step and copies the rows cached so far into the wider
layout. A 2100-token run through the 1 → 4, 4 → 16 and 16 → 64 steps,
compared against a run that always streams the full window, produced
identical hidden states at every position checked and identical top-1 tokens
for all 2100.

Measured on the SmolLM2 135M engine:

| Window | NPU time per token |
|---|---:|
| 128 tokens (35-token prompt) | 10.0 ms |
| 8192 tokens (full window) | about 80 ms |

The 80 ms figure is the DMA floor for the design: a dispatch streams 368 MB
(four objects per slice, 64 slices, 30 layers, 3 KV heads, 16 KB per object)
at the measured 4.8 GB/s. Short prompts do not pay it because the window is
still small.

`npu_llm/tests/validate_engine_npu.py` still compares the engine against the
chunked graphs, so it passes `context_length=64`: the chunked path remains a
64-position implementation.

### How the Qwen engine reaches 8192 positions

The Qwen2.5 hub runs the same three passes, but each one covers seven query
heads instead of three and also carries the current token's own score,
exponential and weighted value. Those kernels are nearly all of the hub's
16 KB of program memory; the tile loops of the compiled window share what is
left. This is a code-size limit, not a data limit: the cache, the joined
vector and the broadcast vector all still fit in tile data memory.

The kernels were merged to keep them small (the score-and-exponential loop is
one out-of-line function used by both the sums and the weights pass, the
current token's sums and the inverse of its total are one kernel, the values
pass shares the tile pass's accumulation, and the BF16 rounding is one
function). What decides the window is the optimization level: at `-O2` even a
one-slice graph overflows, at `-Os` four 128-token slices link and a fifth does
not, and `-Oz` leaves room for all sixty-four, at 15.2 KB of the 16 KB.

`-Oz` only builds *correctly* if the FP32 emulation stays inline. The toolchain
returns wrong results from a helper that takes an FP32 vector by value once it
is called out of line, and `-Oz` inlines far less than `-Os`; compiled plainly
at `-Oz` every logit came out NaN. The BF16 rounding, the BF16/FP32 product and
the FP32 product now carry `always_inline`, and `emu_exp` and the reciprocal
stay out of line on purpose (they are the expensive ones to duplicate).

Measured on the Qwen engine: a run at position 128 streaming 64 slices
produces logits bit-identical to the same position streamed in 4 slices; a
2100-token prompt grows through the 1 → 4 → 16 → 64 slice steps, prefill at
about 115 ms per position in the 2048-position window and 163 ms near the end,
and then decodes at 307 ms per token with the full 8192-position window (the
64-slice dispatch streams about 393 MB of cache); the 12-token CPU BF16
reference gate agrees 12/12 with no rejected near-ties.

## Static Decoder Projection Arithmetic

For Qwen2.5-0.5B, the native fused graph uses hidden size `896`, intermediate
size `4864`, QKV projection size `1152`, and `24` decoder layers. Per layer,
the four linear projections alone require:

| Projection | MAC calculation | MACs/layer |
|---|---:|---:|
| QKV | `1152 × 896` | 1,032,192 |
| Output projection | `896 × 896` | 802,816 |
| Gate + up projection | `(2 × 4864) × 896` | 8,716,288 |
| Down projection | `4864 × 896` | 4,358,144 |
| **Projection subtotal** |  | **14,909,440** |

Across 24 layers, the projection subtotal is **357,826,560 MACs/token**.
This excludes RMSNorm, RoPE, residual operations, SwiGLU, cache work, and
attention. It is therefore a lower bound on decoder arithmetic, not a timing
model.

For example, an assumed sustained rate of 78 GMAC/s would yield a projection
floor of about **4.59 ms/token** (`357.83M / 78G`) before those omitted
operations. That is arithmetic under an explicit assumption, not a hardware
measurement. It must not be compared directly with measured Qwen step latency
(the token-agreement gate records it as `npu_median_seconds` in
`qwen-token-agreement.json`) or used to assign the remaining time to any phase.
The 274 ms/token figure previously quoted here came from an older, since
removed measurement and is not current evidence.

## Candidate Areas for Measurement

The source and existing benchmark protocol identify these areas as useful
experiments, without claiming a speedup until they are benchmarked:

- Profile XRT submission and completion timing separately from whole-token
  latency.
- Measure CPU LM-head and tokenization costs with the exact validated model
  and prompt.
- Compare the default persistent W8 cache against the opt-in native Q4_K/Q6_K
  kernels. The comparison must include first-use packing, warm-token latency,
  cache hit/upload bytes, and numerical agreement on the pinned model.
- Measure prompt-prefix reuse separately from cold prefill: run
  `scripts/benchmark_native.py` with and without `--prefix-cache`. The default
  resets the cache before each timed run so TTFT stays comparable with older
  results.
- Measure continuous batching or pipelining only with fixed prompt, context,
  generation length, warm-up, and stability criteria from `BENCHMARKS.md`.
- Run any XDNA2 port as a separate hardware-validation effort; XDNA2 is not
  supported by the current XDNA1 implementation.

Until these measurements exist, benchmark data should be added only to release
evidence artifacts, following the no-invented-data policy in `BENCHMARKS.md`.
