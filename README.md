# xLSTM-Metal: High-Performance xLSTM for Apple Silicon

[![PyPI version](https://img.shields.io/pypi/v/xlstm-metal.svg)](https://pypi.org/project/xlstm-metal/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Apple_Silicon-MLX_%2B_Metal-black.svg)](https://github.com/ml-explore/mlx)

Production-ready xLSTM (Extended LSTM) implementation optimized for Apple Silicon using MLX, Metal 4 (`mpp::tensor_ops`) & `simdgroup_matrix` kernels, zero-copy `mmap` safetensors loading, and an OpenAI-compatible HTTP/SSE server.

**PyPI**: https://pypi.org/project/xlstm-metal/  
**Author**: Sydney Renee (The Solace Project)  
**Email**: sydney@solace.ofharmony.ai  
**License**: Apache 2.0

## Quick Start

```bash
# Install from PyPI (Apple Silicon)
pip install xlstm-metal
# Or run without installing via uvx
uvx xlstm-metal --version

# Inspect checkpoint architecture & EOG stop tokens (header-only, no weights loaded)
xlstm-metal info --model ./xlstm_7b_model

# Generate text (streaming via checkpoint detokenizer)
xlstm-metal generate --model ./xlstm_7b_model --prompt "The capital of France is" --max-tokens 50 --stream

# Interactive CLI mode
xlstm-metal generate --model ./xlstm_7b_model --interactive

# Start the OpenAI-compatible HTTP/SSE server
xlstm-metal serve --model ./xlstm_7b_model --port 8080 --max-tokens-cap 512 --repetition-penalty 1.15
```

*(From a source checkout, `python generate.py ...` and `python serve.py ...` work identically.)*

## Simple Python API

xLSTM-Metal loads safetensors checkpoints via zero-copy `mmap` + `mx.from_dlpack` with automatic configuration and NCPS structure discovery:

```python
from xlstm_metal import TokenizerBlock, TokenizerConfig, xLSTMRunner

# Load a compatible mLSTM checkpoint (zero-copy mmap + background disk prefetch)
runner = xLSTMRunner("xlstm_7b_model", prefetch="background")
tokenizer = TokenizerBlock(TokenizerConfig(model_path="xlstm_7b_model"))

try:
    prompt_ids = tokenizer.encode("The capital of France is").tolist()

    # Streaming generation with UTF-8-safe incremental detokenization
    detok = tokenizer.make_detokenizer(skip_special_tokens=True)
    for token_id in runner.stream_generate(
        prompt_ids,
        max_tokens=64,
        temperature=0.7,
        top_k=40,
        repetition_penalty=1.1,
    ):
        detok.add_token(token_id)
        print(detok.last_segment, end="", flush=True)
    detok.finalize()
    print(detok.last_segment)
finally:
    runner.close()
```

Non-blocking `asyncio` loading is also supported via `await xLSTMRunner.create_async("xlstm_7b_model")`.

## What's New

See [CHANGELOG.md](CHANGELOG.md) for the complete release history and commit digest. Recent milestones include:

- **PyPI package & installed CLI (`xlstm-metal`):** Published on PyPI (`pip install xlstm-metal` / `uvx xlstm-metal`) with console scripts `xlstm-metal` (`serve`, `generate`, `info`), `xlstm-serve`, `xlstm-generate`, and clean top-level lazy imports (`from xlstm_metal import xLSTMRunner, ...`).
- **Metal 4 & `simdgroup_matrix` chunkwise kernels (`mlx_jit`):** Competing Metal 4 `mpp::tensor_ops` cooperative-tensor and register-resident `simdgroup_matrix<T, 8, 8>` mLSTM prefill kernels behind an occupancy-aware `auto` selector (`simdgroup` Phase 1 + `mpp` Phase 2 on xLSTM-7B shapes), plus a fused register-resident single-kernel Metal loop for decode (`S = 1`) and short tails (`S < 64`).
- **Upstream `xlstm-jax` / HuggingFace parity:** Replaced uncentered `MultiHeadRMSNormCell` in `mLSTMOutputCell` with fused register-resident Metal `MultiHeadLayerNormCell` (exact two-pass mean-centered variance, zero WAR races, zero decode latency penalty), separated `norm_eps` from recurrent `eps`, aligned total `qk_dim`/`v_dim` rounding, and added `max_inference_chunksize` streaming for long sequences (`5.445e-7` relative L2 vs HuggingFace `xLSTMBlock` on real `xlstm_7b_model` Block 0 weights).
- **Zero-copy `mmap` safetensors arena:** Parallel `ThreadPoolExecutor` and non-blocking `asyncio` divide-and-conquer UBC prefetch (`mincore` + `F_RDADVISE` + `pread`), supporting both sharded and single-file `model.safetensors` checkpoints with ~0.15 GiB private RSS on xLSTM-7B.
- **OpenAI-compatible HTTP/SSE API server (`xlstm-metal serve`):** Stdlib `ThreadingHTTPServer` serving `/v1/models`, `/v1/completions`, and `/v1/chat/completions` with SSE streaming, disconnect cancellation, a dedicated `xlstm-gpu` MLX worker thread, and constant-memory `RecurrentPrefixCache` (`C, n, m`).
- **Checkpoint-driven tokenizer & sampling controls:** Removed hardcoded vocabulary/token defaults; added `TokenizerSettings` (supporting `config.json`, `generation_config.json`, `tokenizer_config.json`, `special_tokens_map.json`, `tokenizer.json`, and `chat_template.jinja`), sparse-vocab-safe streaming BPE/SPM detokenizers, direct-logit no-softmax sampling, and `repetition_penalty` / `presence_penalty` / `frequency_penalty`.
- **PyTorch MPS (`torch_native`) fixes:** Fixed `SoftCapCell` import, MPS Metal stream synchronization and `storage_offset` handling in `.mm` extensions, 3D `RMSNormCell` reshape, and `F.logsigmoid` stability (`9.537e-7` max abs diff vs HuggingFace `xLSTMBlock` on MPS).

## OpenAI-Compatible API Server (`xlstm-metal serve`)

`xlstm-metal serve` (also available as `xlstm-serve` or `python serve.py`) exposes an OpenAI-compatible HTTP/SSE server using Python's stdlib `ThreadingHTTPServer` (no FastAPI/Uvicorn required), routing MLX work onto a dedicated `xlstm-gpu` worker thread and caching recurrent `(C, n, m)` prefix states across multi-turn conversations:

```bash
# Start server on 127.0.0.1:8080
xlstm-metal serve \
  --model ./xlstm_7b_model \
  --host 127.0.0.1 \
  --port 8080 \
  --max-tokens-cap 512 \
  --repetition-penalty 1.15 \
  --stop-token-ids 0 \
  --cache-sessions 2
```

**Endpoints:**
- `GET /v1/models` — advertises the loaded model ID
- `POST /v1/completions` — text completions (blocking JSON or SSE `stream: true`)
- `POST /v1/chat/completions` — chat completions (uses checkpoint `chat_template.jinja` / `tokenizer_config.json` when present, `--chat-template <path>` if provided, or clean multi-turn plain-transcript formatting with automatic `\nUser:` / `\nAssistant:` stop strings and leading-space normalization for base checkpoints)

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "xlstm_7b_model",
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "max_tokens": 64,
    "temperature": 0.0
  }'
```

**Notes for base checkpoints (`NX-AI/xLSTM-7b`):**
- `xLSTM-7b` is a predominantly pretrained base model with no `chat_template` and an exported `eos_token_id: 2` (`!`) alongside `<|endoftext|>` (`0`). By default, `xLSTM-Metal` honors the checkpoint's declared EOG stop set `[0, 2]`; pass `--stop-token-ids 0` when you want generation to stop only on `<|endoftext|>` (and your stop strings).
- Use `--max-tokens-cap` and mild `--repetition-penalty` (e.g. `1.1–1.15`) when connecting coding/chat clients (such as OpenCode) that send very large `max_completion_tokens` limits.

## CLI Usage (`xlstm-metal`)

All commands below also work via `xlstm-generate` / `xlstm-serve` or `python generate.py` / `python serve.py` from a checkout:

```bash
# Basic generation
xlstm-metal generate --model ./xlstm_7b_model --prompt "Once upon a time"

# Streaming generation with sampling & repetition penalty
xlstm-metal generate --model ./xlstm_7b_model \
  --prompt "The future of AI" \
  --max-tokens 200 \
  --temperature 0.7 \
  --top-k 40 \
  --repetition-penalty 1.1 \
  --stream

# Override checkpoint stop tokens (stop only on <|endoftext|> ID 0)
xlstm-metal generate --model ./xlstm_7b_model \
  --prompt "Congratulations on your graduation" \
  --stop-token-ids 0 \
  --max-tokens 64

# Interactive mode
xlstm-metal generate --model ./xlstm_7b_model --interactive

# Header-only model & EOG info (skips loading weight tensors)
xlstm-metal info --model ./xlstm_7b_model

# Control cold-start disk prefetching (background | blocking | none)
xlstm-metal generate --model ./xlstm_7b_model --prompt "Hello" --prefetch blocking --load-workers 16

# Print NCPS wiring structure
xlstm-metal generate --model ./xlstm_7b_model --prompt "Test" --show-wiring
```

## Architecture

The port uses sLSTM modules for training work and mLSTM for inference. The current MLX inference constructor builds mLSTM blocks; detecting sLSTM or attention keys does not enable those blocks in `WiredxLSTM`. See [Inference and Memory Status](docs/INFERENCE_STATUS.md) for state handling and planned extensions.

### Core Components

1. **`WiredxLSTM`** ([wired_xlstm.py](xlstm_metal/mlx_jit/models/wired_xlstm.py)) — Top-level model assembling blocks from NCPS `AutoWiring`, supporting `last_only=True` next-token readout and `max_inference_chunksize` streaming across blocks so very long prompts stay bounded in activation memory without any hard context-length cap.
2. **NCPS Auto-Wiring** ([auto_wiring.py](xlstm_metal/mlx_jit/wiring/auto_wiring.py)) — Introspects `model.safetensors.index.json` or single-file `model.safetensors` headers to discover block count, types, and connectivity without hardcoded dimensions.
3. **mLSTM Metal Kernels** ([mlstm_chunkwise/](xlstm_metal/mlx_jit/blocks/mlstm/mlstm_chunkwise/)) —
   - **Prefill (`S >= 64`):** Two-phase chunkwise kernels competing Metal 4 `mpp::tensor_ops` ([mlstm_chunkwise_mpp.py](xlstm_metal/mlx_jit/blocks/mlstm/mlstm_chunkwise/forward/mlstm_chunkwise_mpp.py)) and register-resident `simdgroup_matrix<T, 8, 8>` ([mlstm_chunkwise_simdgroup.py](xlstm_metal/mlx_jit/blocks/mlstm/mlstm_chunkwise/forward/mlstm_chunkwise_simdgroup.py)), with automatic fallback when Metal 4 is unavailable.
   - **Decode & Short Tails (`S < 64`):** Single-kernel register-resident `simdgroup` recurrent loop ([mlstm_recurrent_kernel_cell.py](xlstm_metal/mlx_jit/blocks/mlstm/mlstm_chunkwise/mlstm_recurrent_kernel_cell.py)).
   - **Norms & Gating:** Vectorized `float4` / `simd_sum` `RMSNormCell` (with fused residual add) and register-resident `MultiHeadLayerNormCell` ([rmsnorm.py](xlstm_metal/mlx_jit/blocks/rms_norm/rmsnorm.py)), plus zero-sync `SoftCapCell` ([softcap.py](xlstm_metal/mlx_jit/blocks/soft_cap/softcap.py)) and `@mx.compile` SwiGLU/OGate fusion.
4. **Zero-Copy Safetensors Arena** ([safetensors_mmap.py](xlstm_metal/mlx_jit/utils/safetensors_mmap.py)) — Maps original checkpoint bytes via `mmap` + `mx.from_dlpack` with multi-threaded and `asyncio` UBC prefetching.
5. **Generation Engine & OpenAI Server** ([generate.py](xlstm_metal/mlx_jit/generate.py), [server.py](xlstm_metal/mlx_jit/server.py)) — Stateful generation, direct-logit sampling (`temperature`, `top_k`, opt-in `top_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`), checkpoint-driven `TokenizerSettings`, streaming UTF-8 detokenizers, and `RecurrentPrefixCache`.

### Model Architecture Flow

```
Input Token IDs [B, S]
  ↓ embedding (token → vector)
Embeddings [B, S, D]
  ↓ blocks[0..N-1]  (chunked by max_inference_chunksize when S is large)
      residual = x
      x = norm_mlstm(x)                  # RMSNormCell (float4 + simd_sum)
      x, state = mlstm_cell(x, state)    # chunkwise MPP/simdgroup + MultiHeadLayerNormCell + ogate
      x = x + residual

      residual = x
      x = norm_ffn(x)                    # RMSNormCell (fused with residual add)
      x = ffn(x)                         # @mx.compile SwiGLU (silu(proj_up_gate) * proj_up → proj_down)
      x = x + residual
  ↓ (slice last row when last_only=True)
  ↓ out_norm (RMSNormCell)
  ↓ lm_head (Linear projection)
  ↓ soft_cap (output_logit_soft_cap * tanh(x / cap))
  ↓ direct-logit sampling (penalties → temperature → top-k / opt-in top-p)
Generated Tokens
```

## Model Support & Context Length

- **Official Checkpoint:** `NX-AI/xLSTM-7b` — 32 mLSTM blocks, `embedding_dim=4096`, `num_heads=8`, `qk_head_dim=256`, `v_head_dim=512`, `vocab_size=50304`, FP32 safetensors (~27.5 GB across 6 shards).
- **Context Length:** xLSTM has no positional embeddings or growing KV cache, so inference has **no hard context-length ceiling** (constant ~128 MiB float32 `C` state per batch item across all 32 blocks, plus `n`/`m` normalizers). The released `NX-AI/xLSTM-7b` checkpoint was pretrained with `context_length = 8192` tokens (per `arXiv:2503.13427`); longer sequences run smoothly via `max_inference_chunksize` streaming with gradual memory decay rather than positional collapse.
- **Custom Checkpoints:** Compatible mLSTM checkpoints with standard HuggingFace `config.json` architectural keys and single-file or sharded safetensors weights load without hardcoded geometry.

## Installation

```bash
# Install from PyPI (Apple Silicon)
pip install xlstm-metal

# Optional extras: PyTorch MPS backend, HuggingFace parity tests, dev tools
pip install "xlstm-metal[torch]"
pip install "xlstm-metal[hf,dev]"

# Or install editable from source
git clone https://github.com/MLXPorts/xLSTM-metal.git
cd xLSTM-metal
pip install -e .

# Download xLSTM-7B from HuggingFace (~27.5 GB FP32 across 6 shards)
python scripts/downloads/download_model.py
# Or download manually from https://huggingface.co/NX-AI/xLSTM-7b into ./xlstm_7b_model
```

## Performance & Verification

Measured on **Apple M3 Ultra** with `xlstm_7b_model` (FP32, 32 blocks, 6.87B params):

- **Kernel parity vs HuggingFace `xLSTMBlock`:** `5.445e-7` relative L2 (`dY = 6.676e-6`) on real xLSTM-7B Block 0 (`S=72, L=64`); `9.537e-7` max abs diff on `torch_native` MPS `mLSTMBlock`.
- **Safetensors `mmap` loading:** Cold load `28.54 s` (~963 MB/s, ~96% of 10 Gbps USB SSD wire speed); warm return `19.4 ms`; private RSS `0.146 GiB` (down from `25.6 GiB`).
- **Prefill & decode throughput:** ~`1,375–1,405 tok/s` chunkwise prefill at 6.5K–24K context; ~`24–37 tok/s` autoregressive decode; `~430–515 ms` multi-turn TTFT with `RecurrentPrefixCache` at 24K+ cached tokens.

Run the kernel competition benchmark locally:

```bash
# Quick comparison: Metal 4 MPP vs simdgroup_matrix vs MLX vs fused decode loop
PYTHONPATH=. python bench/bench_mlstm_kernels.py --quick

# Full tile/simdgroup tuning sweep
PYTHONPATH=. python bench/bench_mlstm_kernels.py --sweep
```

## Development & Testing

### Repository Structure

```
├── generate.py                          # CLI text generation & interactive runner
├── serve.py                             # OpenAI-compatible HTTP/SSE API server CLI
├── run_pytest.py                        # Test suite runner
├── bench/
│   └── bench_mlstm_kernels.py           # Metal 4 MPP vs simdgroup_matrix vs MLX benchmark
├── xlstm_metal/
│   ├── __init__.py                      # Version & lazy top-level API exports
│   ├── cli.py                           # Installed CLI entry points (xlstm-metal, xlstm-serve, xlstm-generate)
│   ├── mlx_jit/                         # Primary MLX + Metal backend
│   │   ├── generate.py                  # xLSTMRunner (stateful & streaming generation)
│   │   ├── server.py                    # OpenAI HTTP/SSE engine & RecurrentPrefixCache
│   │   ├── tokenizer/                   # Checkpoint TokenizerSettings, Jinja & streaming detokenizers
│   │   ├── models/                      # WiredxLSTM model
│   │   ├── wiring/                      # NCPS AutoWiring discovery
│   │   ├── blocks/                      # mLSTM (MPP/simdgroup/loop), sLSTM, RMSNorm, MultiHeadLayerNorm, SoftCap, FFN
│   │   └── utils/                       # Zero-copy mmap loader, config loader, dtype utils
│   └── torch_native/                    # PyTorch MPS + custom Metal extension backend
├── tests/                               # Parity, loader, tokenizer, and server test suites
├── docs/                                # Architecture and stability documentation
└── scripts/                             # Model downloaders and benchmark utilities
```

### Running Tests

```bash
# Run core Metal 4 / simdgroup / HF parity, mmap loader, tokenizer, server, and PyPI packaging suites
PYTHONPATH=. python run_pytest.py \
  tests/test_mlstm_metal4_vs_simdgroup.py \
  tests/test_safetensors_mmap_loader.py \
  tests/test_tokenizer_settings_and_generation.py \
  tests/test_openai_server.py \
  tests/test_pypi_package.py -v

# Run full pytest discovery
PYTHONPATH=. python run_pytest.py
```

### Contributing

This is an independent port to Apple Silicon. Contributions are welcome! Please:

1. Follow the coding style and zero-mock policy in [AGENTS.md](AGENTS.md)
2. Add tests for new features and numerical fixes
3. Update documentation and [CHANGELOG.md](CHANGELOG.md) as needed

## Credits and Attribution

### This Port

**xLSTM-Metal** is an independent Apple Silicon port using MLX and Metal.

- **Author**: Sydney Renee
- **Organization**: The Solace Project
- **Email**: sydney@solace.ofharmony.ai
- **Repository**: https://github.com/MLXPorts/xLSTM-metal

### Original Research & Weights

- Beck, M., Pöppel, K., Spanring, M., Auer, A., Prudnikova, O., Kopp, M., Klambauer, G., Brandstetter, J., & Hochreiter, S. (2024). *xLSTM: Extended Long Short-Term Memory*. `arXiv:2405.04517`.
- Beck, M., Pöppel, K., Lippe, P., Kurle, R., Blies, P. M., Klambauer, G., Böck, S., & Hochreiter, S. (2025). *xLSTM 7B: A Recurrent LLM for Fast and Efficient Inference*. `arXiv:2503.13427`.
- Official xLSTM-7B model weights provided by [NX-AI](https://huggingface.co/NX-AI/xLSTM-7b) under Apache 2.0 license.
- Built on [MLX](https://github.com/ml-explore/mlx), Apple's machine learning framework for Apple Silicon.

## License

Apache License 2.0. See [LICENSE](LICENSE) for full text.

## Citation

```bibtex
@article{beck2024xlstm,
  title={xLSTM: Extended Long Short-Term Memory},
  author={Beck, Maximilian and P{\"o}ppel, Korbinian and Spanring, Markus and Auer, Andreas and Prudnikova, Oleksandra and Kopp, Michael and Klambauer, G{\"u}nter and Brandstetter, Johannes and Hochreiter, Sepp},
  journal={arXiv preprint arXiv:2405.04517},
  year={2024}
}

@article{beck2025xlstm7b,
  title={xLSTM 7B: A Recurrent LLM for Fast and Efficient Inference},
  author={Beck, Maximilian and P{\"o}ppel, Korbinian and Lippe, Phillip and Kurle, Richard and Blies, Patrick M. and Klambauer, G{\"u}nter and B{\"o}ck, Sebastian and Hochreiter, Sepp},
  journal={arXiv preprint arXiv:2503.13427},
  year={2025}
}
```

## Documentation

- [Changelog](CHANGELOG.md)
- [Inference and Memory Status](docs/INFERENCE_STATUS.md)
- [MLX Architecture Guide](docs/ARCHITECTURE.md)
- [NCPS Wiring System](docs/NCPS_WIRING.md)
- [Numerical Stability](docs/NUMERICAL_STABILITY.md)
- [Developer Guide](AGENTS.md)

## Requirements

- **Hardware**: Apple Silicon (M1 / M2 / M3 / M4)
- **OS**: macOS 13.0+ (Metal 4 `mpp::tensor_ops` kernels activate automatically on supported macOS/Metal toolchains, falling back cleanly to `simdgroup_matrix` otherwise)
- **Python**: 3.9+
- **MLX**: Latest release from `pip install mlx`

---

*This is an unofficial implementation optimized for Apple Silicon. For the original research and reference implementation, see the xLSTM papers and [NX-AI/xlstm-jax](https://github.com/NX-AI/xlstm-jax).*
