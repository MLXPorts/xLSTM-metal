# Changelog

All notable changes to this project are documented here. Entries are derived from commit history, grouped by release,
with a commit‑by‑commit digest. Items related to external projects removed from the repo are omitted.

## [0.4.0] - 2026-12-13

Highlights

### PyPI Package (`xlstm-metal`) & CI Publishing
- **Console scripts & lazy top-level exports:** Added [xlstm_metal/cli.py](xlstm_metal/cli.py) exposing installed
  console entry points `xlstm-metal` (`serve`, `generate`, `info`), `xlstm-generate`, and `xlstm-serve` in
  [pyproject.toml](pyproject.toml), plus lazy top-level exports and `__version__ = "0.4.0"` in
  [xlstm_metal/__init__.py](xlstm_metal/__init__.py) and clean wheel/sdist rules in [MANIFEST.in](MANIFEST.in)
  (including `.metal` and `.mm` kernels while excluding weights, tests, caches, and `.env`).
- **Self-contained GitHub Actions PyPI workflow:** Added [.github/workflows/publish-pypi.yml](.github/workflows/publish-pypi.yml)
  triggered on `v*` tags and manual `workflow_dispatch` (with `dry_run` toggle and `pypi`/`testpypi` target),
  building wheel + sdist, running `twine check --strict`, smoke-testing installed console entry points, and uploading
  via `PYPI_API_TOKEN` or automatic PyPI OIDC Trusted Publishing (`id-token: write`) with zero external actions.

### Metal 4, SIMD-Group & Fused MLX Kernels
- **Competing chunkwise prefill kernels (`mlx_jit`):** Added Metal 4 `mpp::tensor_ops` cooperative-tensor kernels
  ([mlstm_chunkwise_mpp.py](xlstm_metal/mlx_jit/blocks/mlstm/mlstm_chunkwise/forward/mlstm_chunkwise_mpp.py)) and
  register-resident `simdgroup_matrix<T, 8, 8>` kernels
  ([mlstm_chunkwise_simdgroup.py](xlstm_metal/mlx_jit/blocks/mlstm/mlstm_chunkwise/forward/mlstm_chunkwise_simdgroup.py))
  for both Phase 1 (`recurrent_fw_C`) and Phase 2 (`parallel_fw_Hintra`), wired behind an occupancy-aware `auto`
  selector (`simdgroup` Phase 1 + `mpp` Phase 2 on xLSTM-7B shapes), mixed-dtype `(T, C_T)` Phase 2, a 4-term `log1p`
  polynomial for saturated forget gates, pinned single-source Phase 1 SIMD `vecB` scans, and fixed legacy scalar
  kernels with threadgroup bounds guards.
- **Fused register-resident decode & short-tail loop:** Added a single-kernel `simdgroup` loop in
  [mlstm_recurrent_kernel_cell.py](xlstm_metal/mlx_jit/blocks/mlstm/mlstm_chunkwise/mlstm_recurrent_kernel_cell.py)
  that keeps `C` in registers across `t = 0..S-1` for decode (`S = 1`) and tails (`S < 64`), plus an optional bit-exact
  `denom[S]` pre-pass (`split_denom=False` default based on interleaved M3 Ultra benchmarks).
- **RMSNorm, SoftCap & elementwise fusion:** Upgraded `RMSNormCell` to `simd_sum` with `float4` vectorization, fused
  residual add, head-major layout support, and `float16`; upgraded `SoftCapCell` with `float16` and Python-scalar cap
  validation; removed 162 per-pass GPU→CPU `.item()` sync stalls; added `@mx.compile` SwiGLU and output-gate fusion.
- **Kernel competition benchmark:** Added [bench/bench_mlstm_kernels.py](bench/bench_mlstm_kernels.py) (`--quick`,
  `--sweep`).

### Upstream `xlstm-jax` / HuggingFace Parity & Long-Context Streaming
- **Fused Metal `MultiHeadLayerNormCell`:** Replaced uncentered `MultiHeadRMSNormCell` in `mLSTMOutputCell` (both
  `mlx_jit` and `torch_native`) with mean-centered two-pass `MultiHeadLayerNorm` matching upstream `NX-AI/xlstm-jax`
  and HuggingFace `xLSTMMultiHeadLayerNorm`, using dedicated `tg_mean`/`tg_inv_std` threadgroup scalars (zero WAR
  races, zero barriers for `num_sg == 1`, +2 µs at decode). Resolved a 42.37% logit divergence on 6.5K-token prompts
  and verified `5.445e-7` relative L2 parity against HuggingFace `xLSTMBlock` on real `xlstm_7b_model` Block 0 weights.
- **Architecture & numerical alignment:** Separated `norm_eps` from recurrent `eps`; fixed total vs per-head
  `qk_dim`/`v_dim` rounding in both `mlx_jit` and `torch_native` `mLSTMBlock`; fixed exact unaligned parallel chunk
  carry (`S % L != 0`); added zero-copy `as_dtype`, `last_only=True` readout, no-softmax direct-logit top-k/Gumbel
  sampling, and `max_inference_chunksize` streaming across blocks in `WiredxLSTM` (unbounded context length without
  quadratic memory growth).

### Zero-Copy `mmap` Safetensors Loader
- Added [safetensors_mmap.py](xlstm_metal/mlx_jit/utils/safetensors_mmap.py) (`mmap` + `mx.from_dlpack`) with
  `ThreadPoolExecutor` and non-blocking `asyncio` divide-and-conquer prefetch (`mincore` + `fcntl(F_RDADVISE)` +
  `os.pread`), single-file `model.safetensors` support, header-only `infer_config_from_safetensors`, and `--info`
  weight skipping (`36.82 s → 28.54 s` cold load, `860 ms → 19.4 ms` warm return, `25.6 GiB → 0.146 GiB` private RSS
  on `xlstm_7b_model`).

### Checkpoint-Driven Tokenizer, Sampling Controls & OpenAI API Server
- **Checkpoint metadata & streaming detokenizer:** Added [tokenizer/settings.py](xlstm_metal/mlx_jit/tokenizer/settings.py)
  reading `config.json`, `generation_config.json`, `tokenizer_config.json`, `special_tokens_map.json`, `tokenizer.json`,
  and `chat_template.jinja` (with llama.cpp EOG family exclusions, sandboxed Jinja2 chat templates, and sparse-vocab-safe
  `BPEStreamingDetokenizer` / `SPMStreamingDetokenizer`); removed hardcoded `50304/0/0/1` defaults and silent config
  fallbacks.
- **OpenAI-compatible HTTP/SSE server:** Added [serve.py](serve.py) and [server.py](xlstm_metal/mlx_jit/server.py)
  serving `/v1/models`, `/v1/completions`, and `/v1/chat/completions` (blocking + SSE streaming + client-disconnect
  cancellation + CORS) on a dedicated `xlstm-gpu` MLX worker thread with constant-memory `RecurrentPrefixCache`
  (`C, n, m`), safe `shutdown()`, upfront HTTP 400 validation, and multi-turn plain-transcript leading-space
  normalization.
- **Sampling & stop controls:** Added `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `--stop-token-ids`,
  `--repetition-penalty`, and `--stream` to [generate.py](generate.py), plus `--max-tokens-cap` and repeatable
  `--stop` to [serve.py](serve.py).

### PyTorch MPS (`torch_native`) Fixes
- Fixed broken `SoftCap` import in `mLSTMProjectionCell`, added `at::mps::getCurrentMPSStream()->synchronize(COMMIT_AND_WAIT)`
  and `storage_offset()` handling in `rms_norm_extension.mm` and `soft_cap_extension.mm` (fixing an async `.contiguous()`
  zero-read race on MPS), added 3D reshape and fp32 upcast in `RMSNormCell` / `SoftCapCell`, and switched recurrent
  forget gates to `F.logsigmoid` (`9.537e-7` max abs diff vs HuggingFace `xLSTMBlock` on MPS).

### Tests
- Added comprehensive parity, loader, tokenizer, and HTTP/SSE test suites (`tests/test_mlstm_metal4_vs_simdgroup.py`,
  `tests/test_safetensors_mmap_loader.py`, `tests/test_tokenizer_settings_and_generation.py`,
  `tests/test_openai_server.py`) — **137 passed, 8 skipped** including HuggingFace `xLSTMBlock` parity (MLX + MPS) and
  live 32-block `xlstm_7b_model` checks.

Commit digest

- e525fc9 fix(server): prevent leading-space snowball across multi-turn plain-transcript chat
- abc01a4 fix(torch_native,mlstm): fix SoftCapCell import, MPS Metal stream sync, 3D RMSNorm reshape, and total qk/v dim rounding
- f869f67 feat(generate,server): add repetition/presence/frequency penalties, stop-token/cap controls, and safe shutdown
- e9f85b6 fix(mlstm,norm): align multihead_norm with xlstm-jax/HF MultiHeadLayerNorm and add chunked long-context streaming
- 7bbfcef feat(server): add OpenAI-compatible HTTP/SSE chat and completions API server with recurrent prefix cache
- 4929f34 fix(tokenizer,config): remove hardcoded IDs/defaults, add checkpoint EOG admission, Jinja templates, and streaming detokenizer
- 2963bd0 perf(loader): add zero-copy mmap safetensors arena with threaded and asyncio prefetch
- a5b2c36 test(mlx_jit): add FlashKern-audit regression tests and default single-kernel recurrent tail
- f1331b9 perf(mlx_jit): add bit-exact denom[S] tail pre-pass and @mx.compile SwiGLU/OGate fusion
- 63e7b4a perf(mlx_jit): tune auto selector, mixed-dtype Phase 2, float4/residual/head-major RMSNorm
- 08e738e perf(mlx_jit): add 4-term log1p polynomial, pinned Phase 1 SIMD vecB scan, and legacy guards
- 1c12eac fix(mlx_jit): zero-copy as_dtype, unaligned parallel carry, last-row readout, no-softmax sampling
- 37c3530 perf(mlx_jit): add competing Metal 4 MPP and simdgroup_matrix mLSTM chunkwise kernels
- 0245cf9 perf(mlx_jit): add fused register-resident Metal loop for mLSTM decode and short tails
- 8d13d2e perf(mlx_jit): upgrade RMSNorm to simd_sum, add fp16, remove 162 host sync stalls

## [0.3.0] - 2025-11-12

Highlights

- MLX-first architecture rewrite (`xlstm_metal.mlx_jit`) alongside PyTorch MPS parity (`xlstm_metal.torch_native`).
- NCPS-inspired `AutoWiring` and `WiredxLSTM` model-agnostic checkpoint discovery from safetensors structure.
- Initial compiled Metal kernels integrated into `mlstm_chunkwise`, consolidated canonical FFN blocks, and config
  serialization across mLSTM/sLSTM blocks.

Commit digest (selected)

- 3d65774 docs(inference): clarify mLSTM support and memory status (#27)
- 2bb2e45 Refactor code structure for improved readability and maintainability
- 30b21a2 Fix config serialization across mLSTM/sLSTM blocks (#26)
- 270835a Ncps bugfix (#25)
- afa05cf Complete NCPS makeover
- fc4e3a2 Vendor ncps-mlx and create xLSTM NCPS cells
- a5b2632 Integrate compiled Metal kernels into mlstm_chunkwise

## [0.2.0] - 2025-09-02

Highlights

- Ray compiled prefill: optional asyncio actors with concurrency groups; optional Ray Compiled Graphs (beta) for
  steady‑state chunk execution; prefill tok/s gauges.
- xltop: decode tok/s sparkline from CSV tails; better non‑curses parity.
- Optimizer: GA/random sweeps with JSONL/CSV telemetry; plotting utility.
- Memory watchdog: integrated across Ray workers; preserves GPU‑only (`PYTORCH_ENABLE_MPS_FALLBACK=0`).
- Runner: improved defaults, dashboard/keep‑alive flags, stats/mem logs.
- Experiments: variable quantization demo; clean Ray shutdown on exit.
- Docs/ops: expanded agents guide, tuning and observability notes; policy pre‑commit hook; ignore `runs/` outputs.

Commit digest

- b315fd7 release(v0.2.0): version bump, CHANGELOG, README quick start, Ray shutdown in varquant experiment, ignore
  runs/, pre‑commit policy hook; include Ray driver and xltop updates
- 8ea7c2e Add signal handling and stats tracking to xLSTM scripts
- a24adc8 Refactor code structure for improved readability and maintainability
- 2758c23 Add xLSTM‑7B model download and loading scripts
- 03290e1 Merge pull request #12 (feature/cfc‑hybrid)
- 6c7b6d0 Journal: add guide, index, first entries; journal helpers (render_summary)
- 63d2d4e Packaging: add pyproject.toml; make tools.{telem,harvest} importable; expose console scripts
- ff18c40 Checkpoint: docs + telemetry updates (casual)
- 48aecad Docs: add research journal, provenance; probes + tests
- 4106858 Telemetry: add trace_hash + TelemetryLogger; integrate into trainer/demo
- fea7887 Tighten bolts: shape/assert guards; GPU‑aware tests
- 48daaa1 Phase‑key fusion for MemoryCube keys; ponder trainer; wire times
- 918ed98 Docs: add CONTEXT_SEED and CHANGELOG; link from overview
  (former HRM-related notes removed)
- 57bb3b9 feature(cfc‑hybrid): CfC‑hybrid override in chunkwise drivers (queued/ray)
- ac200c7 feature(cfc‑hybrid): top‑k sparse bias option in CfC calibrator; CLI `--cfc-topk`
- 247969c feature(cfc‑hybrid): add CfC logit calibrator (experimental) and CLI flags
- 37fb9be Checkpoint: docs + monitoring + Ray hygiene + TUI + experiments (CfC + DCC + reversible)
- f769cac Docs(paper): scaffold outline/abstract/references; tools(plot): add plot_opt_results.py
- 6397c02 Docs(experiments): capture post‑optimization ideas (side‑channel, hierarchy tokens, multi‑timescale…)
- a6dae67 feat(mps/opt): add `--prompt-file`, seed/tag/logging to optimizer
- ebac42b feat(mps/opt): add observability to optimizer (JSONL + CSV + run meta)
- a19b50f Chore(checkpoint): summarize MPS xLSTM progress
- fe50d0b Docs(plan): formalize sLSTM + multi‑kernel scheduling roadmap
- 3f11728 feat(mps/opt): add optimizer script (random + GA) for backend parameters
- 267469a feat(mps/ray): Ray actor‑based chunkwise backend (local_mode=1; GPU‑only; warm‑up; registry)
- 7386977 feat(mps/queue): streams‑safe queued chunkwise; warm‑up; autoscale; tuning flags
- 7c285c4 Chore(repo): remove embedded repos used for reference only (skipped details)
- 4289f40 feat(mps): Apple/MPS compiled backends + queued chunkwise for xLSTM
- 7971cbb Implement PyTorch JIT + Metal integration for xLSTM
- bfde744 Research and implement PyTorch Metal kernel integration
- d2560bd Add complete Metal kernel xLSTM implementation
- 4915551 Add unified Metal‑optimized xLSTM implementation
- e7fecd0 Initial commit: xLSTM implementation suite

Compatibility notes

- Default chunkwise backend is `chunkwise--ray_compiled_steps` (Ray local‑mode by default).
- With dashboard mode, actors are cleaned up and Ray auto‑shutdowns unless `XLSTM_RAY_AUTOSHUTDOWN=0`.

## [0.1.0] - 2025-08 (inferred)

Highlights

- Baseline Apple Silicon MPS path with compiled step and queued chunkwise prefill.
- Early PyTorch JIT + Metal integration, unified Metal‑optimized variants.
- Initial optimizer harness and foundational docs.

Commit digest (high‑level)

- 4289f40 feat(mps): Apple/MPS compiled backends + queued chunkwise for xLSTM
- 7971cbb Implement PyTorch JIT + Metal integration for xLSTM
- bfde744 Research and implement PyTorch Metal kernel integration
- d2560bd Add complete Metal kernel xLSTM implementation
- 4915551 Add unified Metal‑optimized xLSTM implementation
- e7fecd0 Initial commit

[0.4.0]: https://github.com/MLXPorts/xLSTM-metal/compare/3d65774...v0.4.0
[0.3.0]: https://github.com/MLXPorts/xLSTM-metal/releases/tag/v0.3.0
[0.2.0]: https://github.com/MLXPorts/xLSTM-metal/releases/tag/v0.2.0
[0.1.0]: https://github.com/MLXPorts/xLSTM-metal/releases/tag/v0.1.0
