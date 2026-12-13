"""Metal-Accelerated RMS Normalization – MLX Implementation

Overview
--------
Root Mean Square (RMS) normalization is a simplified variant of layer
normalization that omits mean centering and only rescales by the RMS:

  RMSNorm(x) = (x / RMS(x)) * weight
  where RMS(x) = sqrt(mean(x²) + eps)

This is computationally cheaper than full LayerNorm (no mean subtraction,
no variance bias correction) and empirically performs similarly for
transformer-style models.

Why RMSNorm?
------------
- **Efficiency**: One pass (sum of squares), no mean centering.
- **Stability**: The additive epsilon prevents division by zero.
- **Performance**: In large models (e.g., LLaMA, xLSTM), RMSNorm matches
  LayerNorm quality with ~15% less compute.

Metal Acceleration
------------------
This implementation uses a custom Metal kernel for Apple Silicon that:
  1. Parallelizes sum-of-squares reduction across threads in a threadgroup
  2. Uses shared memory (threadgroup memory) for partial sums
  3. Supports mixed precision (float32 accumulation with bfloat16 I/O)
  4. Fuses RMS computation and weight scaling into a single kernel launch

Force Float32 Reductions
------------------------
When `force_float32_reductions=True`, the kernel accumulates squared values
in float32 even if inputs are bfloat16. This prevents precision loss in
long reductions (e.g., dims=4096) where bfloat16's limited mantissa can
cause drift.

Multi-Head Variants
-------------------
The module also provides `MultiHeadRMSNormCell` which applies RMSNorm
independently per head (useful for mLSTM output processing). The per-head
statistics ensure each head's activations are normalized separately before
being flattened and projected.

Usage
-----
Standard RMSNorm for backbone layers:
  norm = RMSNormCell(dims=4096, eps=1e-6, force_float32_reductions=True)
  out = norm(x)  # x: [B, S, 4096]

Multi-head variant (for mLSTM output):
  norm = MultiHeadRMSNormCell(num_heads=8, head_dim=512, eps=1e-6)
  out = norm(x)  # x: [B, S, 8, 512] -> [B, S, 4096]

Parity
------
Logic mirrors torch-native RMSNorm implementations for cross-backend testing.
"""

from __future__ import annotations

import os
from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from xlstm_metal.mlx_jit.utils.dtype_utils import as_dtype

_HEADER = """#include <metal_stdlib>\nusing namespace metal;\n"""

_RMS_TEMPLATE = r"""
    using scalar_t = @SCALAR@;
    using accum_t = @ACCUM@;

    uint tg_size = params[2];
    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint simd_lane = tid & 31u;
    uint simd_id = tid >> 5u;
    uint num_sg = tg_size >> 5u;

    uint rows = params[0];
    uint cols = params[1];

    if (row >= rows) {
        return;
    }

    uint base_idx = row * cols;

    accum_t local_sum = accum_t(0.0);
    for (uint idx = tid; idx < cols; idx += tg_size) {
        accum_t val = accum_t(inp[base_idx + idx]);
        local_sum += val * val;
    }

    // Lockstep SIMD-group reduction (no threadgroup memory or barrier needed when num_sg == 1)
    float sg_sum = simd_sum(float(local_sum));
    float total_sum = sg_sum;

    threadgroup float sg_partials[8];
    if (num_sg > 1u) {
        if (simd_lane == 0u) {
            sg_partials[simd_id] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float v = (simd_lane < num_sg) ? sg_partials[simd_lane] : 0.0f;
            float reduced = simd_sum(v);
            if (simd_lane == 0u) {
                sg_partials[0] = reduced;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        total_sum = sg_partials[0];
    }

    accum_t mean = accum_t(total_sum) / accum_t(cols);
    accum_t eps = accum_t(eps_param[0]);
    accum_t rms_inv = accum_t(rsqrt(float(mean + eps)));

    for (uint idx = tid; idx < cols; idx += tg_size) {
        accum_t val = accum_t(inp[base_idx + idx]) * rms_inv;
        val = val * accum_t(weight[idx]);
        out[base_idx + idx] = scalar_t(val);
    }
"""


class RMSNormMetalKernel(nn.Module):
    """Reusable Metal kernel for RMSNorm with dtype-specific compilation.

    Compiles and caches Metal shaders on-demand based on input dtype and
    precision settings. The kernel implements a parallel reduction for
    computing mean(x²) followed by element-wise rescaling.

    Kernel Strategy
    ---------------
    - Thread count per row: min(256, cols)
    - Each thread accumulates partial sum over its assigned columns
    - Threadgroup barrier synchronizes partial sums
    - Thread 0 reduces threadgroup partials to compute RMS
    - All threads apply RMS scaling and weight multiplication

    Parameters
    ----------
    None (stateless, kernel cache is instance attribute)

    Methods
    -------
    build(dtype, force_float32) -> metal_kernel
        Compile and return cached kernel for given dtype/precision.
    apply(inputs_2d, weight, eps, force_float32) -> output_2d
        Execute kernel on 2D-reshaped input.
    """
    def __init__(self) -> None:
        super().__init__()
        # cache keyed by (dtype, force_float32)
        self._kernels: dict[tuple[mx.Dtype, bool], Optional[mx.fast.metal_kernel]] = {}

    def build(self, dtype: mx.Dtype, force_float32: bool):
        key = (dtype, force_float32)
        if key in self._kernels and self._kernels[key] is not None:
            return self._kernels[key]

        if dtype == mx.float32:
            scalar = "float"
            dtype_tag = "fp32"
        elif dtype == mx.bfloat16:
            scalar = "bfloat"
            dtype_tag = "bf16"
        elif dtype == mx.float16:
            scalar = "half"
            dtype_tag = "fp16"
        else:
            raise TypeError(f"RMSNorm kernel only supports float32/float16/bfloat16, got {dtype}")

        accum = "float" if force_float32 else scalar
        source = _RMS_TEMPLATE.replace("@SCALAR@", scalar).replace("@ACCUM@", accum)

        kernel = mx.fast.metal_kernel(
            name=f"rms_norm_{dtype_tag}_{int(force_float32)}",
            input_names=["inp", "weight", "eps_param", "params"],
            output_names=["out"],
            header=_HEADER,
            source=source,
        )
        self._kernels[key] = kernel
        return kernel

    def __call__(self, dtype: mx.Dtype, force_float32: bool):
        return self.build(dtype, force_float32)

    def apply(
            self,
            inputs_2d: mx.array,
            weight: mx.array,
            eps: mx.array,
            force_float32: bool,
    ) -> mx.array:
        rows, cols = inputs_2d.shape
        # Always size threadgroup as a multiple of 32 (1..8 SIMD groups) for lockstep simd_sum.
        if cols <= 32:
            tg = 32
        else:
            tg = min(256, ((cols + 31) // 32) * 32)
        params = mx.array([rows, cols, tg], dtype=mx.uint32)
        kernel = self(inputs_2d.dtype, force_float32)
        threadgroup = (tg, 1, 1)
        grid = (rows * tg, 1, 1)
        (out,) = kernel(
            inputs=[inputs_2d, weight, eps, params],
            output_shapes=[inputs_2d.shape],
            output_dtypes=[inputs_2d.dtype],
            grid=grid,
            threadgroup=threadgroup,
        )
        return out


class RMSNormCell(nn.Module):
    """NCPS-style RMSNorm cell using Metal-accelerated kernel.

    Wraps the Metal kernel with NCPS-compatible interface (stateless,
    composable). Handles arbitrary input shapes by flattening to 2D,
    applying the kernel, and reshaping back.

    Parameters
    ----------
    dims : int
        Feature dimension (last axis of input).
    eps : float, default 1e-6
        Numerical stability epsilon.
    use_weight : bool, default True
        Whether to apply learnable weight scaling.
    force_float32_reductions : bool, default True
        Force float32 accumulation in reduction (recommended for bfloat16).
    kernel : RMSNormMetalKernel | None, optional
        Custom kernel instance (default creates new).
    debug_compare : bool | None, optional
        Enable torch reference comparison (for validation).
    param_dtype : mx.Dtype, default mx.float32
        Dtype for weight parameter.

    Returns (forward)
    -----------------
    output : mx.array, same shape as input
        RMS-normalized and weight-scaled activations.
    """
    def __init__(
            self,
            dims: int,
            eps: float = 1e-6,
            use_weight: bool = True,
            force_float32_reductions: bool = True,
            kernel: Optional[RMSNormMetalKernel] = None,
            debug_compare: Optional[bool] = None,
            param_dtype: mx.Dtype = mx.float32,
    ) -> None:
        super().__init__()
        self.dims = dims
        self.force_float32 = force_float32_reductions
        self.use_weight = use_weight
        dtype = mx.float32 if self.force_float32 else param_dtype
        self._eps = mx.array([eps], dtype=dtype)
        self.kernel = kernel or RMSNormMetalKernel()
        if use_weight:
            self.weight = mx.ones((dims,), dtype=dtype)
        env_flag = os.environ.get("XLSTM_DEBUG_RMSNORM")
        self.debug_compare = debug_compare if debug_compare is not None else bool(int(env_flag)) if env_flag else False

    def build(self, dtype: mx.Dtype) -> None:
        self.kernel.build(dtype, self.force_float32)

    def precompile(self, dtypes: tuple[mx.Dtype, ...]) -> None:
        for dtype in dtypes:
            self.build(dtype)

    def __call__(self, x: mx.array) -> mx.array:
        """Apply RMSNorm using Metal kernel.

        Parameters
        ----------
        x : mx.array [..., dims]
            Input tensor (arbitrary leading dimensions).

        Returns
        -------
        output : mx.array [..., dims]
            Normalized output matching input shape and dtype.
        """
        orig_shape = x.shape
        last_dim = orig_shape[-1]
        target_dtype = mx.float32 if self.force_float32 else x.dtype
        x_arr = mx.contiguous(as_dtype(x, target_dtype))
        rows = int(x_arr.size // last_dim)
        x_2d = x_arr.reshape(rows, last_dim)
        if self.use_weight:
            weight = as_dtype(self.weight, x_arr.dtype)
        else:
            weight = mx.ones((last_dim,), dtype=x_arr.dtype)
        eps = as_dtype(self._eps, x_arr.dtype)
        out_2d = self.kernel.apply(x_2d, weight, eps, force_float32=self.force_float32)
        out = as_dtype(out_2d.reshape(orig_shape), x.dtype)

        if self.debug_compare:
            if mx.any(mx.isnan(out)).item():
                raise ValueError(
                    "RMSNormCell produced NaNs; consider enabling norm_reduction_force_float32 "
                    "or using float32 compute_dtype instead of bfloat16"
                )
            self._compare_with_torch(x, out)

        return out

    def _compare_with_torch(self, x: mx.array, out: mx.array) -> None:
        try:
            import torch
        except ImportError:  # pragma: no cover
            return

        x_np = x.to_numpy()
        w_np = self.weight.to_numpy() if self.use_weight else None
        x_t = torch.from_numpy(x_np).to(torch.float32)
        ref = x_t * torch.rsqrt(torch.mean(x_t * x_t, dim=-1, keepdim=True) + float(self.eps.item()))
        if w_np is not None:
            ref = ref * torch.from_numpy(w_np).to(torch.float32)
        ref_np = ref.numpy().astype(out.dtype)
        diff = mx.max(mx.abs(out - mx.array(ref_np, dtype=out.dtype))).item()
        assert diff < 1e-3, f"RMSNorm mismatch (max abs diff {diff})"


class MultiHeadRMSNormCell(nn.Module):
    """Multi-head RMSNorm applying per-head normalization then flattening.

    Normalizes each head independently over head_dim, then reshapes to
    [B, S, NH * DH] and applies a shared flat weight. Used in mLSTM
    output cells where per-head statistics improve stability.

    Per-Head Normalization
    ----------------------
    For input [B, S, NH, DH]:
      1. Compute RMS(x[:,:,h,:]) for each head h
      2. Normalize: x_norm[:,:,h,:] = x[:,:,h,:] / RMS_h
      3. Flatten: [B, S, NH, DH] -> [B, S, NH*DH]
      4. Scale: x_norm * weight (weight is flat [NH*DH])

    Why Per-Head?
    -------------
    Different heads may learn different activation scales. Independent
    normalization prevents one head from dominating and improves gradient
    flow across heads.

    Parameters
    ----------
    num_heads : int
        Number of attention heads (NH).
    head_dim : int
        Dimension per head (DH).
    eps : float, default 1e-6
        Numerical stability epsilon.
    force_float32_reductions : bool, default True
        Force float32 accumulation in RMS computation.
    kernel : RMSNormMetalKernel | None, optional
        Shared kernel instance (default creates new).
    param_dtype : mx.Dtype, default mx.float32
        Dtype for weight parameter.

    Returns (forward)
    -----------------
    output : mx.array [B, S, NH * DH]
        Normalized and flattened multi-head activations.
    """
    def __init__(
            self,
            num_heads: int,
            head_dim: int,
            eps: float = 1e-6,
            force_float32_reductions: bool = True,
            use_weight: bool = True,
            debug_compare: Optional[bool] = None,
            param_dtype: mx.Dtype = mx.float32,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.use_weight = use_weight
        self.inner = RMSNormCell(
            dims=head_dim,
            eps=eps,
            use_weight=False,
            force_float32_reductions=force_float32_reductions,
            debug_compare=debug_compare,
            param_dtype=param_dtype,
        )
        if use_weight:
            dtype = mx.float32 if force_float32_reductions else param_dtype
            self.weight = mx.ones((num_heads * head_dim,), dtype=dtype)

    def build(self, dtype: mx.Dtype) -> None:
        self.inner.build(dtype)

    def precompile(self, dtypes: tuple[mx.Dtype, ...]) -> None:
        for dtype in dtypes:
            self.build(dtype)

    def __call__(self, x: mx.array) -> mx.array:
        B, S, NH, DH = x.shape
        if NH != self.num_heads or DH != self.head_dim:
            raise ValueError("MultiHeadRMSNormCell received mismatched dimensions")
        y = self.inner(x)
        y_flat = y.reshape(B, S, -1)
        if self.use_weight:
            w = as_dtype(self.weight, y_flat.dtype)
            y_flat = mx.multiply(w, y_flat)
        return y_flat


__all__ = [
    'RMSNormMetalKernel',
    'RMSNormCell',
    'MultiHeadRMSNormCell',
]
