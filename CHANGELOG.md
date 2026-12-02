# Changelog

- Raise the Qwen2.5 0.5B engine's streamed window from 512 to 8192 positions.
  The hub's attention kernels are nearly the whole 16 KB of tile program
  memory, so the tile loops of the compiled window decide the cap: at `-Os`
  four 128-token slices linked, at `-Oz` sixty-four do (15.2 KB). `-Oz` only
  produces correct numbers once the FP32 helpers it stops inlining say
  `always_inline` — compiled plainly at `-Oz` every logit was NaN. Verified on
  the NPU: the same position streamed in 4 and in 64 slices gives
  bit-identical logits, a 2100-position run grows through the 1 → 4 → 16 slice
  steps, and the CPU BF16 reference gate still agrees 12/12.

- Share the context window between prompt and reply instead of reserving the
  whole reply budget out of the prompt. `max_new_tokens` now bounds the output
  and is capped at the positions the prompt leaves free, so a prompt is only
  shortened when it cannot fit on its own and a request as large as the context
  is no longer rejected. Raise the terminal chat's default output bound from 32
  tokens, which was too small for a usable answer.

- Raise the hardware context from a fixed 64 tokens to 8192. The decoder engine
  now streams the K/V cache from DDR in 128-token slices and keeps only one
  slice plus the softmax bookkeeping in tile memory; attention makes three
  passes over the streamed keys (maximum, summed exponentials, weighted
  values), which leaves the 64-token arithmetic unchanged. The streamed window
  grows through 128, 512, 2048 and 8192 tokens, so short prompts keep their
  per-token cost. Context length comes from the decoder argument,
  `HAWKPOINT_CONTEXT`, or the converted model's declaration, up to 8192; the
  chunked layer graphs (`HAWKPOINT_ENGINE=0`) remain a 64-position path. The
  Qwen2.5 engine streams the same way but its hub tile's program memory caps
  the window at 512 positions, and it now says so instead of failing the
  build; its attention kernels were also merged and shared to fit in 16 KB.

- Add OpenAI-compatible `logit_bias` support to the sampling runtime, both
  completion endpoints, and the terminal chat (`--logit-bias TOKEN=BIAS`): a
  per-token additive bias in `-100`–`100` (at most 1024 entries) applied after
  penalties and before temperature, so biased requests stay deterministic at
  `temperature: 0`. Invalid maps are rejected with `400 invalid_request_error`
  before inference admission, and the live OpenAPI schema plus
  `docs/openapi.json` document the field.

- Add automated model quality, answer accuracy, and perplexity evaluation tool (`npu_llm/tools/eval_model.py`)
  supporting multi-domain prompt benchmarks, per-token cross-entropy and perplexity calculation via token
  logprobs, category breakdowns, quality SLA gates (`--min-accuracy`, `--max-perplexity`), and text/JSON/Markdown reports.
- Add `inspect`, `benchmark`, and `eval` modes to `launcher.py` and interactive selector menu (options 1 through 7).
- Add dedicated unit test suites `npu_llm/tests/test_eval_model.py` and `tests/test_launcher.py`.
- Add `make eval` target to `Makefile` and include new test suites in CI workflow.
- Require Bearer token authentication on OpenMetrics endpoint `GET /metrics` and declare security
  requirement in OpenAPI 3.1.0 specification.
- Explicitly reject unsupported `suffix` and unsupported `best_of` (`best_of != n`) in `/v1/completions`.
- Add `render` and `video` groups to `compose.yaml` for host `/dev/accel` non-root container permissions.
- Improve SVG architecture diagrams with channel routing detours avoiding intermediate GEMV tiles.
- Add finite and positive validation for `margin_threshold` and fix text format file writing in offline harness.
- Serve live OpenAPI 3.1.0 specification at `GET /openapi.json` and export static schema
  at `docs/openapi.json` covering all authenticated completions, model discovery, probes, and telemetry.
- Add zero-dependency Python API client demonstration (`examples/api_client_example.py`)
  supporting real-time SSE streaming, TTFT/TPS calculation, text completions, and mock self-testing.
- Add developer `Makefile` with canonical targets (`test`, `doctor`, `inspect`, `benchmark`,
  `chat`, `api`, `openwebui`, `docker-build`, `lint`, and `clean`).
- Add model inspection and validation tool (`npu_llm/tools/inspect_model.py`)
  supporting parameter breakdown analysis, weight binary size and SHA-256 verification,
  streaming memory bandwidth estimations, and text/JSON/Markdown reporting.
- Add system preflight diagnostics doctor tool (`scripts/doctor.py`) and launcher integration
  (`launcher.py doctor`) verifying Linux kernel, CPU vector extensions (AVX2), `/dev/accel`
  permissions, `amdxdna` kernel module, XRT userspace libraries, and port availability
  with actionable remediation guidance.
- Add interactive and remote OpenAI HTTP API streaming client mode to `npu_llm/chat.py`
  with automatic local API server discovery, live token streaming, latency and TTFT
  telemetry, and interactive session commands (`/reset`, `/stats`, `/models`, `/exit`).
- Add `chat` mode selection to `launcher.py` for direct interactive terminal chat sessions.
- Add root informational endpoint `GET /` to `api_server.py` reporting service readiness
  and discoverable endpoint route paths.
- Add automated API benchmark tool (`scripts/benchmark_api.py`) measuring latency percentiles
  (min, p50, p95, p99), streaming Time To First Token (TTFT), decode tokens/second,
  Prometheus metrics deltas, and exporting text, JSON, and GitHub Markdown reports with SLA checks.
- Add comprehensive Prometheus scrape configuration, alert rules, Kubernetes probe YAML
  manifests, and API benchmarking guides to `docs/OPERATIONS.md`.
- Add Prometheus / OpenMetrics monitoring endpoint (`GET /metrics`) tracking
  total requests, active concurrent requests, generated and prompt token counters,
  inference duration summaries, and worker restarts.
- Add Kubernetes probe aliases (`GET /health/live` and `GET /health/ready`).
- Add support and validation for `echo`, `suffix`, and `best_of` parameters in
  OpenAI-compatible text completions (`POST /v1/completions`).
- Add structured JSON (`--format json`) and terminal ASCII grid (`--format text`)
  exports to the IRON AIE2 Array and ObjectFifo dataflow visualizer (`visualize_graph.py`).
- Add Markdown summary table reporting (`--format markdown`) and reproducible
  random seed control (`--seed`) to the offline cross-placement logit agreement harness.
- Add OpenAI-compatible text completions endpoint (`POST /v1/completions`)
  supporting raw string and array prompts with prompt window truncation
  (`encode_prompt_window`) and direct text generation (`generate_text`).
- Support multiple candidate choices generation (`n` parameter between 1 and 8)
  for both `/v1/chat/completions` and `/v1/completions`, including non-streaming
  and SSE streaming indexed choices.
- Add containerized runtime environment via `Dockerfile` and multi-service
  `compose.yaml` with hardware NPU accel device mapping and Open WebUI service orchestration.
- Add IRON AIE2 Array and ObjectFifo dataflow visualizer tool
  (`npu_llm/tools/visualize_graph.py`) exporting standalone responsive SVGs and
  Graphviz DOT representations for SmolLM, Qwen2.5, and chunked decoders.
- Add offline simulation and evaluation benchmark harness
  (`tests/offline_benchmark_harness.py`) for teacher-forced cross-placement logit
  agreement verification across CPU, GPU, and NPU without requiring physical hardware.
- Integrate visualizer and offline benchmark harness test coverage into GitHub Actions CI.
- Fix shutdown past the drain deadline by cancelling the worker independently
  of the generation lock; prevent queued work from restarting a closed engine.
- Check quick-test model coverage against the real checkpoint catalog.

- Default hardware acceptance to 100 native requests (25 per model) and
  25 per Ollama placement. Keep the 1,000-request budgets available through
  an explicit manual `endurance` profile; manual release-workflow runs never
  publish. Reports and release notes distinguish quick from endurance evidence.

- Add opt-in streaming usage chunks via `stream_options.include_usage`.
- Report sanitized SSE inference errors instead of silently ending streams.
- Close generation iterators deterministically on timeout or failed writes.
- Validate completion parameter types before inference admission and handle
  non-ASCII invalid bearer tokens without crashing the request handler.
- Apply socket deadlines before reading request headers and bodies, with a
  structured `408` response for stalled request bodies.
- Add offline HTTP and worker cancellation/recovery regression coverage.
- Accept the modern `max_completion_tokens` alias, preserve routes with query
  parameters, and add request IDs plus no-cache/SSE proxy headers.
- Periodically evict idle rate-limit buckets during long-running service.
- Add single-model retrieval, actionable `Retry-After` headers, and graceful
  SIGINT/SIGTERM shutdown with deterministic NPU worker cleanup.
- Drain admitted inference during shutdown, reject new completions with `503`,
  validate the drain timeout, and bound/cancel superseded CI runs.
- Make readiness drain-aware, expose active request counts, and correlate
  access logs and browser-visible response headers with `X-Request-ID`.
- Add a deployment/monitoring/recovery runbook and weekly Dependabot coverage
  for locked Python dependencies and commit-pinned GitHub Actions.


All notable changes are documented here. This project follows semantic
versioning while its public API is experimental.

## [Unreleased]

The repository has Git tags through `v0.1.0-rc.9`; this unreleased work should
ship as the next gated candidate (`v0.1.0-rc.10`) only after the physical
Hawk Point job succeeds. Existing RC tags without GitHub Release records remain
tag history, not published artifacts.

- Add the row-split SmolLM decoder engine (`designs/engine.py`): all 30
  decoder layers and the final RMSNorm run in one NPU dispatch, with six GEMV
  tiles that each read their own weight stream and a hub tile for attention.
  Warm SmolLM2 decode on the validated Hawk Point rises from about 17 to about
  70 token/s and TTFT for the 35-token benchmark prompt drops from about
  1.7 s to 0.3 s. The engine is selected automatically for all-NPU BF16
  SmolLM decoding; `HAWKPOINT_ENGINE=0` restores the chunked layer graphs.
- Run the engine's attention softmax on the vector unit. The AIE2 scalar unit
  has no floating point, so with the scalar softmax one engine dispatch took
  17.1 ms at position 63, against 8.9 ms with the vector softmax.
- Fully unroll the engine's copy loops: llvm-aie `21.0.0.2026072001` compiles
  some 16-lane copy loops into a zero-overhead loop that can hang the core.
- Add a hardware-free test of the engine's weight-stream layout and a
  hardware agreement gate against the CPU BF16 reference.
- Add a Qwen2.5 0.5B decoder engine (`designs/qwen_engine.py`) that also runs
  the final RMSNorm and the LM head on the NPU. Warm decode rises from 1.39 to
  28.8 token/s and TTFT for a 40-token prompt from 25.1 s to 1.0 s, and the
  32-token CPU BF16 reference gate still passes exactly. Its kernels follow
  the reference's FP32 arithmetic through a BF16-split emulation of FP32
  products (`kernels/fp32_emulation.h`).

- Fix corrupted streamed text: tokens were decoded one at a time, so characters
  whose UTF-8 bytes span several byte-level BPE tokens (Turkish `ç`/`Ş` in
  SmolLM2, emoji in both families) were emitted as `�`. Text is now released
  only at character boundaries.
- Reuse the K/V cache across requests: a prompt that starts with the tokens
  already cached, as every multi-turn chat does, resumes prefill after them.
  Usage reports `prompt_tokens_details.cached_tokens`; `HAWKPOINT_PREFIX_CACHE=0`
  disables reuse, and `benchmark_native.py` resets it per run unless
  `--prefix-cache` is passed.
- Shorten long conversations at turn boundaries instead of cutting raw tokens
  from the front, which kept only the tail of the system prompt and started
  mid-turn. Older turns go first, then the end of the system prompt, and only
  then the front of the newest message. The SmolLM acceptance prompt no longer
  fits with the default system prompt, so it now runs without one.
- Encode message content with special-token parsing disabled, so a literal
  `<|im_end|>` in a message can no longer close the turn and forge a system or
  assistant turn.
- Add `stop` sequences (previously accepted and silently ignored) and
  OpenAI-style `logprobs`/`top_logprobs` to the runtime and the API.
- Upload each token's embedding into one persistent XRT buffer instead of
  allocating a new tensor and device handle per decode step.
- Correct the XDNA2 architecture (AIE2P, `npu2`, not AIE4) and remove a stale
  274 ms/token figure from the performance analysis.
- Port the Ollama XDNA patch and release pin from `v0.32.5` to the clean
  upstream `v0.33.3` commit `b79067b0db7417f20108363bc22adb97f35c966a`.
  Hosted CI now reads the tag, commit, and patch filename from
  `release-pins.json`, applies the patch with an explicit `--check`, and runs
  the upstream Go tests before a hardware-gated publication can proceed.
- Clarify the release boundary and placement gate: CPU/CUDA/XDNA text hashes are
  diagnostic only; release correctness uses deterministic per-placement runs,
  real backend-dispatch evidence (including an isolated XDNA-only run), and
  teacher-forced top-1/top-k logit agreement with a low-margin near-tie
  tolerance.
- Add a bounded persistent weight cache to the Ollama backend. Dense tiles and
  selected MoE experts are packed once and unchanged slots remain resident in
  XRT BOs across decode steps. Add opt-in native Q4_K/Q6_K AIE2 kernels and the
  IRON compiler needed to keep GGML blocks quantized while dequantizing inside
  the fused GEMV; generated native xclbins still require the physical gate.
- Split hardware validation into capability-based compatibility mode and
  `--strict-release` certification mode. Compatibility reports retain observed
  kernel, amdxdna, XRT, firmware, and GPU versions without exact-string
  rejection, then run a known-good XRT/AIE probe for device open, hwctx, BO,
  sync, xclbin, and kernel-submit support. Release certification applies the
  exact values from `release-pins.json` on top of those functional checks.
- Add sampling to the runtime, the terminal chat, and the OpenAI-compatible
  endpoint: `temperature`, `top_p`, `top_k`, `repetition_penalty`,
  `presence_penalty`, `frequency_penalty`, and `seed`. Penalties are scored over
  the prompt as well as the generated tokens, filters are applied in the
  llama.cpp/vLLM order, and the sampler is engaged once per emitted token rather
  than once per ingested prompt position. Greedy decoding stays the default: a
  request that sets no sampling field takes the previous code path unchanged, so
  the exact-token acceptance and release gates still hold. An unseeded sampled
  request draws a seed and reports it in `x_hawkpoint_stats.sampling` so the run
  can be replayed. Out-of-range values are rejected with `400` at the HTTP
  boundary and revalidated inside the inference worker before reaching a
  decoder. Adds hardware-free tests for the sampler and the decode loop, plus a
  hardware gate asserting `temperature: 0` reproduces the greedy sequence and a
  seeded sampled run is reproducible.
- Fix the RC3 release blocker: deterministically close the active decoder and
  release its XRT/NPU hardware context before another model loads, in worker
  finally blocks and on worker termination, instead of relying on garbage
  collection. This exhausted the driver's system-wide context pool during long
  model-switching runs (`DRM_IOCTL_AMDXDNA_CREATE_HWCTX` -110,
  `aie2_alloc_resource failed`) and produced one HTTP 500 in the 1,000-completion
  soak.
- Split the hardware endurance coverage: keep the 1,000-completion soak but run
  it as 250 consecutive requests per model, and add a dedicated bounded
  model-switch stress test of at least 100 switches. Both preserve zero-tolerance
  reporting for HTTP failures and amdxdna/XRT/NPU kernel errors.
- Add tests proving an inference error tears down and recreates the worker
  process, and that a model switch deterministically closes the previous decoder.
- Make the XDNA ggml backend opt-in: it advertised one device unconditionally,
  so every model load tried to initialize XDNA and hard-failed with HTTP 500
  when `GGML_XDNA_XCLBIN`/`GGML_XDNA_INSTS` were unset -- breaking all non-XDNA
  (CPU/CUDA) Ollama inference. It now reports zero devices when unconfigured.
- Replace the placement benchmark's byte-for-byte cross-placement text equality
  with a teacher-forced top-1/top-k logit-agreement gate driven through
  `llama-server`. Different backends (CPU/CUDA/XDNA) diverge numerically, so a
  top-1 mismatch fails only when the reference logit margin is at or above a
  tolerance threshold; low-margin near-ties are tolerated. Each placement must
  still complete every request with zero errors, stay deterministic, prove real
  CPU/CUDA/XDNA execution (no silent fallback), and the NPU placement must show
  XDNA dispatch. Exact response hashes remain in the report for information only.

## [0.1.0-rc.3] - 2026-07-29

- Publish full fused-Qwen top-five logit and latency evidence for 32 prefill
  positions while retaining the independent exact 32-token generation gate.
- Classify only bounded BF16 top-two near-ties instead of failing on an
  unstable intermediate argmax, and fail every non-tie divergence.
- Remove the stale claim that the fused Qwen NPU path beats the controlled
  eight-thread CPU baseline.

## [0.1.0-rc.2] - 2026-07-29

- Replace the Qwen agreement prompt that reached EOS before 32 tokens with a
  long-form prompt and a checked-in 32-token CPU BF16 reference sequence.
- Persist CPU, NPU, EOS, and mismatch evidence before failing the release gate.
- Cap BLAS, OpenMP, NumExpr, and Go hardware-job parallelism at eight workers.

## [0.1.0-rc.1] - 2026-07-29

- Make release publication depend on hosted CI and a physical Hawk Point
  correctness, 1,000-completion soak, Ollama install/inference/rollback gate.
- Pin every third-party GitHub Action to a full commit SHA.
- Isolate XRT inference in a restartable worker process with hard termination
  at the request deadline and separate liveness/readiness endpoints.
- Add measured soak evidence and 32-token Qwen CPU BF16/NPU agreement reports.
- Verify the pinned MLIR-AIE/XRT runner environment before hardware work and
  produce a controlled four-placement Ollama benchmark matrix.
- Pin the Ollama source commit and Qwen manifest digest, enforce output
  equality across all four placements, and recycle the XRT worker after every
  inference error.
- Fail the release gate unless XRT, firmware, kernel, amdxdna, GPU driver, and
  CUDA UMD versions match `release-pins.json`; publish the observed stack as
  hardware evidence.

## [0.1.0-alpha.1] - 2026-07-29

### Added

- Native SmolLM and Qwen2.5 XDNA1 runtimes.
- OpenAI-compatible authenticated API and local Open WebUI launcher.
- Historical Ollama v0.32.5 XDNA1 backend patch with CPU/GPU/NPU model
  placement (the supported patch base is now v0.33.3).
- Hash-locked Python environment, pinned model revisions, atomic model
  conversion, and runtime package integrity verification.
- Hosted protocol/converter/Ollama tests and an opt-in self-hosted Hawk Point
  hardware acceptance workflow.
- Security policy, support matrix, benchmark protocol, release checksums,
  SBOM generation, and build provenance workflow.

[0.1.0-alpha.1]: https://github.com/c8dhjp4tyv-bit/hawkpoint-npu-llm/releases/tag/v0.1.0-alpha.1
[0.1.0-rc.1]: https://github.com/c8dhjp4tyv-bit/hawkpoint-npu-llm/compare/v0.1.0-alpha.1...v0.1.0-rc.1
[0.1.0-rc.2]: https://github.com/c8dhjp4tyv-bit/hawkpoint-npu-llm/compare/v0.1.0-rc.1...v0.1.0-rc.2
[0.1.0-rc.3]: https://github.com/c8dhjp4tyv-bit/hawkpoint-npu-llm/compare/v0.1.0-rc.2...v0.1.0-rc.3
[0.1.0-rc.4]: https://github.com/c8dhjp4tyv-bit/hawkpoint-npu-llm/compare/v0.1.0-rc.3...v0.1.0-rc.4
[0.1.0-rc.5]: https://github.com/c8dhjp4tyv-bit/hawkpoint-npu-llm/compare/v0.1.0-rc.4...v0.1.0-rc.5
[0.1.0-rc.6]: https://github.com/c8dhjp4tyv-bit/hawkpoint-npu-llm/compare/v0.1.0-rc.5...v0.1.0-rc.6
[0.1.0-rc.7]: https://github.com/c8dhjp4tyv-bit/hawkpoint-npu-llm/compare/v0.1.0-rc.6...v0.1.0-rc.7
[0.1.0-rc.8]: https://github.com/c8dhjp4tyv-bit/hawkpoint-npu-llm/compare/v0.1.0-rc.7...v0.1.0-rc.8
[0.1.0-rc.9]: https://github.com/c8dhjp4tyv-bit/hawkpoint-npu-llm/compare/v0.1.0-rc.8...v0.1.0-rc.9
