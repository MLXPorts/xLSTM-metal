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

_RMS_REDUCE_TAIL = r"""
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
"""

_RMS_SCALAR_TEMPLATE = (
    r"""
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
"""
    + _RMS_REDUCE_TAIL
    + r"""
    for (uint idx = tid; idx < cols; idx += tg_size) {
        accum_t val = accum_t(inp[base_idx + idx]) * rms_inv;
        val = val * accum_t(weight[idx]);
        out[base_idx + idx] = scalar_t(val);
    }
"""
)

_RMS_VEC4_TEMPLATE = (
    r"""
    using scalar_t = @SCALAR@;
    using vec4_t = @VEC4@;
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

    uint cols4 = cols >> 2;
    device const vec4_t* inp4 = (device const vec4_t*)(inp + row * cols);
    device const vec4_t* w4 = (device const vec4_t*)weight;
    device vec4_t* out4 = (device vec4_t*)(out + row * cols);

    float local_sum = 0.0f;
    for (uint idx = tid; idx < cols4; idx += tg_size) {
        float4 v = float4(inp4[idx]);
        local_sum += dot(v, v);
    }
"""
    + _RMS_REDUCE_TAIL
    + r"""
    float inv_f = float(rms_inv);
    for (uint idx = tid; idx < cols4; idx += tg_size) {
        float4 v = float4(inp4[idx]) * inv_f * float4(w4[idx]);
        out4[idx] = vec4_t(v);
    }
"""
)

_RMS_RESIDUAL_SCALAR_TEMPLATE = (
    r"""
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
        accum_t s = accum_t(inp[base_idx + idx]) + accum_t(res[base_idx + idx]);
        res_out[base_idx + idx] = scalar_t(s);
        local_sum += s * s;
    }
"""
    + _RMS_REDUCE_TAIL
    + r"""
    for (uint idx = tid; idx < cols; idx += tg_size) {
        accum_t val = accum_t(res_out[base_idx + idx]) * rms_inv;
        val = val * accum_t(weight[idx]);
        out[base_idx + idx] = scalar_t(val);
    }
"""
)

_RMS_RESIDUAL_VEC4_TEMPLATE = (
    r"""
    using scalar_t = @SCALAR@;
    using vec4_t = @VEC4@;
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

    uint cols4 = cols >> 2;
    device const vec4_t* inp4 = (device const vec4_t*)(inp + row * cols);
    device const vec4_t* res4 = (device const vec4_t*)(res + row * cols);
    device const vec4_t* w4 = (device const vec4_t*)weight;
    device vec4_t* res_out4 = (device vec4_t*)(res_out + row * cols);
    device vec4_t* out4 = (device vec4_t*)(out + row * cols);

    float local_sum = 0.0f;
    for (uint idx = tid; idx < cols4; idx += tg_size) {
        float4 s = float4(inp4[idx]) + float4(res4[idx]);
        res_out4[idx] = vec4_t(s);
        local_sum += dot(s, s);
    }
"""
    + _RMS_REDUCE_TAIL
    + r"""
    float inv_f = float(rms_inv);
    for (uint idx = tid; idx < cols4; idx += tg_size) {
        float4 v = float4(res_out4[idx]) * inv_f * float4(w4[idx]);
        out4[idx] = vec4_t(v);
    }
"""
)

_MULTIHEAD_RMS_VEC4_TEMPLATE = (
    r"""
    using scalar_t = @SCALAR@;
    using vec4_t = @VEC4@;
    using accum_t = @ACCUM@;

    uint B = params[0];
    uint S = params[1];
    uint NH = params[2];
    uint cols = params[3];
    uint tg_size = params[4];

    uint tg_idx = threadgroup_position_in_grid.x;
    uint total_heads = B * S * NH;
    if (tg_idx >= total_heads) {
        return;
    }

    uint tid = thread_position_in_threadgroup.x;
    uint simd_lane = tid & 31u;
    uint simd_id = tid >> 5u;
    uint num_sg = tg_size >> 5u;

    uint nh = tg_idx % NH;
    uint bs = tg_idx / NH;
    uint b = bs / S;
    uint s = bs % S;

    uint in_base = (@HEAD_MAJOR@)
        ? (((b * NH + nh) * S + s) * cols)
        : ((bs * NH + nh) * cols);
    uint out_base = (bs * NH + nh) * cols;
    uint w_base = nh * cols;

    uint cols4 = cols >> 2;
    device const vec4_t* inp4 = (device const vec4_t*)(inp + in_base);
    device vec4_t* out4 = (device vec4_t*)(out + out_base);
    @W_PTR@

    float local_sum = 0.0f;
    for (uint idx = tid; idx < cols4; idx += tg_size) {
        float4 v = float4(inp4[idx]);
        local_sum += dot(v, v);
    }
"""
    + _RMS_REDUCE_TAIL
    + r"""
    float inv_f = float(rms_inv);
    for (uint idx = tid; idx < cols4; idx += tg_size) {
        float4 v = float4(inp4[idx]) * inv_f;
        @W_MUL@
        out4[idx] = vec4_t(v);
    }
"""
)

_MULTIHEAD_RMS_SCALAR_TEMPLATE = (
    r"""
    using scalar_t = @SCALAR@;
    using accum_t = @ACCUM@;

    uint B = params[0];
    uint S = params[1];
    uint NH = params[2];
    uint cols = params[3];
    uint tg_size = params[4];

    uint tg_idx = threadgroup_position_in_grid.x;
    uint total_heads = B * S * NH;
    if (tg_idx >= total_heads) {
        return;
    }

    uint tid = thread_position_in_threadgroup.x;
    uint simd_lane = tid & 31u;
    uint simd_id = tid >> 5u;
    uint num_sg = tg_size >> 5u;

    uint nh = tg_idx % NH;
    uint bs = tg_idx / NH;
    uint b = bs / S;
    uint s = bs % S;

    uint in_base = (@HEAD_MAJOR@)
        ? (((b * NH + nh) * S + s) * cols)
        : ((bs * NH + nh) * cols);
    uint out_base = (bs * NH + nh) * cols;
    uint w_base = nh * cols;

    accum_t local_sum = accum_t(0.0);
    for (uint idx = tid; idx < cols; idx += tg_size) {
        accum_t val = accum_t(inp[in_base + idx]);
        local_sum += val * val;
    }
"""
    + _RMS_REDUCE_TAIL
    + r"""
    for (uint idx = tid; idx < cols; idx += tg_size) {
        accum_t val = accum_t(inp[in_base + idx]) * rms_inv;
        @W_MUL_SCALAR@
        out[out_base + idx] = scalar_t(val);
    }
"""
)

# Fused per-head LayerNorm (mean-centered two-pass variance, matching upstream
# xlstm-jax & HuggingFace xLSTMMultiHeadLayerNorm). When cols4 <= tg_size
# (all head dims <= 1024 including xLSTM-7B's DH=512), each thread caches its
# float4 in registers so mean, centered variance, and output write perform only
# ONE DRAM read of inp.
_MULTIHEAD_LN_VEC4_TEMPLATE = r"""
    using scalar_t = @SCALAR@;
    using vec4_t = @VEC4@;
    using accum_t = @ACCUM@;

    uint B = params[0];
    uint S = params[1];
    uint NH = params[2];
    uint cols = params[3];
    uint tg_size = params[4];

    uint tg_idx = threadgroup_position_in_grid.x;
    uint total_heads = B * S * NH;
    if (tg_idx >= total_heads) {
        return;
    }

    uint tid = thread_position_in_threadgroup.x;
    uint simd_lane = tid & 31u;
    uint simd_id = tid >> 5u;
    uint num_sg = tg_size >> 5u;

    uint nh = tg_idx % NH;
    uint bs = tg_idx / NH;
    uint b = bs / S;
    uint s = bs % S;

    ulong in_base = (@HEAD_MAJOR@)
        ? ((ulong(b) * ulong(NH) + ulong(nh)) * ulong(S) + ulong(s)) * ulong(cols)
        : (ulong(bs) * ulong(NH) + ulong(nh)) * ulong(cols);
    ulong out_base = (ulong(bs) * ulong(NH) + ulong(nh)) * ulong(cols);
    uint w_base = nh * cols;

    uint cols4 = cols >> 2;
    device const vec4_t* inp4 = (device const vec4_t*)(inp + in_base);
    device vec4_t* out4 = (device vec4_t*)(out + out_base);
    @W_PTR@

    threadgroup float sg_buf[8];
    threadgroup float tg_mean;
    threadgroup float tg_inv_std;
    float inv_cols = 1.0f / float(cols);

    if (cols4 <= tg_size) {
        float4 reg_v = (tid < cols4) ? float4(inp4[tid]) : float4(0.0f);
        float lsum = (tid < cols4) ? ((reg_v.x + reg_v.y) + (reg_v.z + reg_v.w)) : 0.0f;
        float sg_s = simd_sum(lsum);
        float mean_val;
        if (num_sg > 1u) {
            if (simd_lane == 0u) {
                sg_buf[simd_id] = sg_s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u) {
                float v0 = (simd_lane < num_sg) ? sg_buf[simd_lane] : 0.0f;
                float tot = simd_sum(v0);
                if (simd_lane == 0u) {
                    tg_mean = tot * inv_cols;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mean_val = tg_mean;
        } else {
            mean_val = sg_s * inv_cols;
        }

        float4 vc = (tid < cols4) ? (reg_v - mean_val) : float4(0.0f);
        float lvar = (tid < cols4) ? dot(vc, vc) : 0.0f;
        float sg_v = simd_sum(lvar);
        float inv_std;
        if (num_sg > 1u) {
            if (simd_lane == 0u) {
                sg_buf[simd_id] = sg_v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u) {
                float v0 = (simd_lane < num_sg) ? sg_buf[simd_lane] : 0.0f;
                float tot = simd_sum(v0);
                if (simd_lane == 0u) {
                    tg_inv_std = rsqrt(tot * inv_cols + float(eps_param[0]));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            inv_std = tg_inv_std;
        } else {
            inv_std = rsqrt(sg_v * inv_cols + float(eps_param[0]));
        }

        if (tid < cols4) {
            float4 v = vc * inv_std;
            @W_MUL_SINGLE@
            out4[tid] = vec4_t(v);
        }
    } else {
        float lsum = 0.0f;
        for (uint idx = tid; idx < cols4; idx += tg_size) {
            float4 v = float4(inp4[idx]);
            lsum += (v.x + v.y) + (v.z + v.w);
        }
        float sg_s = simd_sum(lsum);
        float mean_val;
        if (num_sg > 1u) {
            if (simd_lane == 0u) {
                sg_buf[simd_id] = sg_s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u) {
                float v0 = (simd_lane < num_sg) ? sg_buf[simd_lane] : 0.0f;
                float tot = simd_sum(v0);
                if (simd_lane == 0u) {
                    tg_mean = tot * inv_cols;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mean_val = tg_mean;
        } else {
            mean_val = sg_s * inv_cols;
        }

        float lvar = 0.0f;
        for (uint idx = tid; idx < cols4; idx += tg_size) {
            float4 vc = float4(inp4[idx]) - mean_val;
            lvar += dot(vc, vc);
        }
        float sg_v = simd_sum(lvar);
        float inv_std;
        if (num_sg > 1u) {
            if (simd_lane == 0u) {
                sg_buf[simd_id] = sg_v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_id == 0u) {
                float v0 = (simd_lane < num_sg) ? sg_buf[simd_lane] : 0.0f;
                float tot = simd_sum(v0);
                if (simd_lane == 0u) {
                    tg_inv_std = rsqrt(tot * inv_cols + float(eps_param[0]));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            inv_std = tg_inv_std;
        } else {
            inv_std = rsqrt(sg_v * inv_cols + float(eps_param[0]));
        }

        for (uint idx = tid; idx < cols4; idx += tg_size) {
            float4 v = (float4(inp4[idx]) - mean_val) * inv_std;
            @W_MUL@
            out4[idx] = vec4_t(v);
        }
    }
"""

_MULTIHEAD_LN_SCALAR_TEMPLATE = r"""
    using scalar_t = @SCALAR@;
    using accum_t = @ACCUM@;

    uint B = params[0];
    uint S = params[1];
    uint NH = params[2];
    uint cols = params[3];
    uint tg_size = params[4];

    uint tg_idx = threadgroup_position_in_grid.x;
    uint total_heads = B * S * NH;
    if (tg_idx >= total_heads) {
        return;
    }

    uint tid = thread_position_in_threadgroup.x;
    uint simd_lane = tid & 31u;
    uint simd_id = tid >> 5u;
    uint num_sg = tg_size >> 5u;

    uint nh = tg_idx % NH;
    uint bs = tg_idx / NH;
    uint b = bs / S;
    uint s = bs % S;

    ulong in_base = (@HEAD_MAJOR@)
        ? ((ulong(b) * ulong(NH) + ulong(nh)) * ulong(S) + ulong(s)) * ulong(cols)
        : (ulong(bs) * ulong(NH) + ulong(nh)) * ulong(cols);
    ulong out_base = (ulong(bs) * ulong(NH) + ulong(nh)) * ulong(cols);
    uint w_base = nh * cols;

    threadgroup float sg_buf[8];
    threadgroup float tg_mean;
    threadgroup float tg_inv_std;
    float inv_cols = 1.0f / float(cols);

    float lsum = 0.0f;
    for (uint idx = tid; idx < cols; idx += tg_size) {
        lsum += float(inp[in_base + idx]);
    }
    float sg_s = simd_sum(lsum);
    float mean_val;
    if (num_sg > 1u) {
        if (simd_lane == 0u) {
            sg_buf[simd_id] = sg_s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float v0 = (simd_lane < num_sg) ? sg_buf[simd_lane] : 0.0f;
            float tot = simd_sum(v0);
            if (simd_lane == 0u) {
                tg_mean = tot * inv_cols;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mean_val = tg_mean;
    } else {
        mean_val = sg_s * inv_cols;
    }

    float lvar = 0.0f;
    for (uint idx = tid; idx < cols; idx += tg_size) {
        float xc = float(inp[in_base + idx]) - mean_val;
        lvar += xc * xc;
    }
    float sg_v = simd_sum(lvar);
    float inv_std;
    if (num_sg > 1u) {
        if (simd_lane == 0u) {
            sg_buf[simd_id] = sg_v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float v0 = (simd_lane < num_sg) ? sg_buf[simd_lane] : 0.0f;
            float tot = simd_sum(v0);
            if (simd_lane == 0u) {
                tg_inv_std = rsqrt(tot * inv_cols + float(eps_param[0]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        inv_std = tg_inv_std;
    } else {
        inv_std = rsqrt(sg_v * inv_cols + float(eps_param[0]));
    }

    for (uint idx = tid; idx < cols; idx += tg_size) {
        accum_t val = accum_t((float(inp[in_base + idx]) - mean_val) * inv_std);
        @W_MUL_SCALAR@
        out[out_base + idx] = scalar_t(val);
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
        # cache keyed by (variant, dtype, force_float32, vec4, ...)
        self._kernels: dict[tuple, Optional[mx.fast.metal_kernel]] = {}

    @staticmethod
    def _dtype_meta(dtype: mx.Dtype) -> tuple[str, Optional[str], str]:
        if dtype == mx.float32:
            return "float", "float4", "fp32"
        if dtype == mx.bfloat16:
            return "bfloat", None, "bf16"
        if dtype == mx.float16:
            return "half", "half4", "fp16"
        raise TypeError(f"RMSNorm kernel only supports float32/float16/bfloat16, got {dtype}")

    @staticmethod
    def _select_tg(cols: int, vec4: bool) -> int:
        work = (cols >> 2) if vec4 else cols
        tg = 32 if work <= 32 else min(256, ((work + 31) // 32) * 32)
        if tg < 32 or tg > 256 or (tg & 31) != 0:
            raise ValueError(f"RMSNorm threadgroup size must be 32..256 (multiple of 32), got {tg}")
        return tg

    def build(self, dtype: mx.Dtype, force_float32: bool, vec4: bool = False):
        scalar, vec4_t, dtype_tag = self._dtype_meta(dtype)
        use_vec4 = vec4 and (vec4_t is not None)
        key = ("rms", dtype, force_float32, use_vec4)
        if key in self._kernels and self._kernels[key] is not None:
            return self._kernels[key]

        accum = "float" if force_float32 else scalar
        tmpl = _RMS_VEC4_TEMPLATE if use_vec4 else _RMS_SCALAR_TEMPLATE
        source = tmpl.replace("@SCALAR@", scalar).replace("@ACCUM@", accum)
        if use_vec4:
            source = source.replace("@VEC4@", vec4_t)

        kernel = mx.fast.metal_kernel(
            name=f"rms_norm_{dtype_tag}_{int(force_float32)}_v{int(use_vec4)}",
            input_names=["inp", "weight", "eps_param", "params"],
            output_names=["out"],
            header=_HEADER,
            source=source,
        )
        self._kernels[key] = kernel
        return kernel

    def build_with_residual(self, dtype: mx.Dtype, force_float32: bool, vec4: bool = False):
        scalar, vec4_t, dtype_tag = self._dtype_meta(dtype)
        use_vec4 = vec4 and (vec4_t is not None)
        key = ("rms_res", dtype, force_float32, use_vec4)
        if key in self._kernels and self._kernels[key] is not None:
            return self._kernels[key]

        accum = "float" if force_float32 else scalar
        tmpl = _RMS_RESIDUAL_VEC4_TEMPLATE if use_vec4 else _RMS_RESIDUAL_SCALAR_TEMPLATE
        source = tmpl.replace("@SCALAR@", scalar).replace("@ACCUM@", accum)
        if use_vec4:
            source = source.replace("@VEC4@", vec4_t)

        kernel = mx.fast.metal_kernel(
            name=f"rms_norm_res_{dtype_tag}_{int(force_float32)}_v{int(use_vec4)}",
            input_names=["inp", "res", "weight", "eps_param", "params"],
            output_names=["out", "res_out"],
            header=_HEADER,
            source=source,
        )
        self._kernels[key] = kernel
        return kernel

    def build_multihead(
        self,
        dtype: mx.Dtype,
        force_float32: bool,
        vec4: bool,
        head_major: bool,
        use_weight: bool,
    ):
        scalar, vec4_t, dtype_tag = self._dtype_meta(dtype)
        use_vec4 = vec4 and (vec4_t is not None)
        key = ("mh_rms", dtype, force_float32, use_vec4, head_major, use_weight)
        if key in self._kernels and self._kernels[key] is not None:
            return self._kernels[key]

        accum = "float" if force_float32 else scalar
        tmpl = _MULTIHEAD_RMS_VEC4_TEMPLATE if use_vec4 else _MULTIHEAD_RMS_SCALAR_TEMPLATE
        source = (
            tmpl.replace("@SCALAR@", scalar)
            .replace("@ACCUM@", accum)
            .replace("@HEAD_MAJOR@", "1" if head_major else "0")
        )
        if use_vec4:
            source = (
                source.replace("@VEC4@", vec4_t)
                .replace("@W_PTR@", "device const vec4_t* w4 = (device const vec4_t*)(weight + w_base);" if use_weight else "")
                .replace("@W_MUL@", "v *= float4(w4[idx]);" if use_weight else "")
            )
        else:
            source = source.replace(
                "@W_MUL_SCALAR@",
                "val = val * accum_t(weight[w_base + idx]);" if use_weight else "",
            )

        input_names = ["inp", "weight", "eps_param", "params"] if use_weight else ["inp", "eps_param", "params"]
        kernel = mx.fast.metal_kernel(
            name=f"mh_rms_{dtype_tag}_{int(force_float32)}_v{int(use_vec4)}_hm{int(head_major)}_w{int(use_weight)}",
            input_names=input_names,
            output_names=["out"],
            header=_HEADER,
            source=source,
        )
        self._kernels[key] = kernel
        return kernel

    def build_multihead_layernorm(
        self,
        dtype: mx.Dtype,
        force_float32: bool,
        vec4: bool,
        head_major: bool,
        use_weight: bool,
    ):
        scalar, vec4_t, dtype_tag = self._dtype_meta(dtype)
        use_vec4 = vec4 and (vec4_t is not None)
        key = ("mh_ln", dtype, force_float32, use_vec4, head_major, use_weight)
        if key in self._kernels and self._kernels[key] is not None:
            return self._kernels[key]

        accum = "float" if force_float32 else scalar
        tmpl = _MULTIHEAD_LN_VEC4_TEMPLATE if use_vec4 else _MULTIHEAD_LN_SCALAR_TEMPLATE
        source = (
            tmpl.replace("@SCALAR@", scalar)
            .replace("@ACCUM@", accum)
            .replace("@HEAD_MAJOR@", "1" if head_major else "0")
        )
        if use_vec4:
            source = (
                source.replace("@VEC4@", vec4_t)
                .replace("@W_PTR@", "device const vec4_t* w4 = (device const vec4_t*)(weight + w_base);" if use_weight else "")
                .replace("@W_MUL_SINGLE@", "v *= float4(w4[tid]);" if use_weight else "")
                .replace("@W_MUL@", "v *= float4(w4[idx]);" if use_weight else "")
            )
        else:
            source = source.replace(
                "@W_MUL_SCALAR@",
                "val = val * accum_t(weight[w_base + idx]);" if use_weight else "",
            )

        input_names = ["inp", "weight", "eps_param", "params"] if use_weight else ["inp", "eps_param", "params"]
        kernel = mx.fast.metal_kernel(
            name=f"mh_ln_{dtype_tag}_{int(force_float32)}_v{int(use_vec4)}_hm{int(head_major)}_w{int(use_weight)}",
            input_names=input_names,
            output_names=["out"],
            header=_HEADER,
            source=source,
        )
        self._kernels[key] = kernel
        return kernel

    def __call__(self, dtype: mx.Dtype, force_float32: bool):
        return self.build(dtype, force_float32, vec4=False)

    def apply(
            self,
            inputs_2d: mx.array,
            weight: mx.array,
            eps: mx.array,
            force_float32: bool,
    ) -> mx.array:
        rows, cols = inputs_2d.shape
        use_vec4 = (cols % 4 == 0) and (inputs_2d.dtype in (mx.float32, mx.float16))
        tg = self._select_tg(cols, use_vec4)
        params = mx.array([rows, cols, tg], dtype=mx.uint32)
        kernel = self.build(inputs_2d.dtype, force_float32, vec4=use_vec4)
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

    def apply_with_residual(
            self,
            inputs_2d: mx.array,
            residual_2d: mx.array,
            weight: mx.array,
            eps: mx.array,
            force_float32: bool,
    ) -> tuple[mx.array, mx.array]:
        rows, cols = inputs_2d.shape
        use_vec4 = (cols % 4 == 0) and (inputs_2d.dtype in (mx.float32, mx.float16))
        tg = self._select_tg(cols, use_vec4)
        params = mx.array([rows, cols, tg], dtype=mx.uint32)
        kernel = self.build_with_residual(inputs_2d.dtype, force_float32, vec4=use_vec4)
        threadgroup = (tg, 1, 1)
        grid = (rows * tg, 1, 1)
        out, res_out = kernel(
            inputs=[inputs_2d, residual_2d, weight, eps, params],
            output_shapes=[inputs_2d.shape, inputs_2d.shape],
            output_dtypes=[inputs_2d.dtype, inputs_2d.dtype],
            grid=grid,
            threadgroup=threadgroup,
        )
        return out, res_out

    def apply_multihead(
            self,
            x_4d: mx.array,
            weight: Optional[mx.array],
            eps: mx.array,
            force_float32: bool,
            head_major: bool = False,
    ) -> mx.array:
        if head_major:
            B, NH, S, DH = x_4d.shape
        else:
            B, S, NH, DH = x_4d.shape
        use_vec4 = (DH % 4 == 0) and (x_4d.dtype in (mx.float32, mx.float16))
        use_weight = weight is not None
        tg = self._select_tg(DH, use_vec4)
        params = mx.array([B, S, NH, DH, tg], dtype=mx.uint32)
        kernel = self.build_multihead(
            x_4d.dtype, force_float32, vec4=use_vec4, head_major=head_major, use_weight=use_weight
        )
        inputs = [x_4d, weight, eps, params] if use_weight else [x_4d, eps, params]
        (out,) = kernel(
            inputs=inputs,
            output_shapes=[(B, S, NH * DH)],
            output_dtypes=[x_4d.dtype],
            grid=(B * S * NH * tg, 1, 1),
            threadgroup=(tg, 1, 1),
        )
        return out

    def apply_multihead_layernorm(
            self,
            x_4d: mx.array,
            weight: Optional[mx.array],
            eps: mx.array,
            force_float32: bool,
            head_major: bool = False,
    ) -> mx.array:
        if head_major:
            B, NH, S, DH = x_4d.shape
        else:
            B, S, NH, DH = x_4d.shape
        use_vec4 = (DH % 4 == 0) and (x_4d.dtype in (mx.float32, mx.float16))
        use_weight = weight is not None
        tg = self._select_tg(DH, use_vec4)
        params = mx.array([B, S, NH, DH, tg], dtype=mx.uint32)
        kernel = self.build_multihead_layernorm(
            x_4d.dtype, force_float32, vec4=use_vec4, head_major=head_major, use_weight=use_weight
        )
        inputs = [x_4d, weight, eps, params] if use_weight else [x_4d, eps, params]
        (out,) = kernel(
            inputs=inputs,
            output_shapes=[(B, S, NH * DH)],
            output_dtypes=[x_4d.dtype],
            grid=(B * S * NH * tg, 1, 1),
            threadgroup=(tg, 1, 1),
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
        x_arr = mx.contiguous(x)
        rows = int(x_arr.size // last_dim)
        x_2d = x_arr.reshape(rows, last_dim)
        if self.use_weight:
            weight = as_dtype(self.weight, x_arr.dtype)
        else:
            weight = mx.ones((last_dim,), dtype=x_arr.dtype)
        eps = as_dtype(self._eps, mx.float32)
        out_2d = self.kernel.apply(x_2d, weight, eps, force_float32=self.force_float32)
        out = out_2d.reshape(orig_shape)

        if self.debug_compare:
            if mx.any(mx.isnan(out)).item():
                raise ValueError(
                    "RMSNormCell produced NaNs; consider enabling norm_reduction_force_float32 "
                    "or using float32 compute_dtype instead of bfloat16"
                )
            self._compare_with_torch(x, out)

        return out

    def forward_with_residual(self, x: mx.array, residual: mx.array) -> tuple[mx.array, mx.array]:
        """Fused residual add + RMSNorm: returns (RMSNorm(x + residual), x + residual)."""
        orig_shape = x.shape
        last_dim = orig_shape[-1]
        x_arr = mx.contiguous(x)
        r_arr = mx.contiguous(as_dtype(residual, x_arr.dtype))
        rows = int(x_arr.size // last_dim)
        x_2d = x_arr.reshape(rows, last_dim)
        r_2d = r_arr.reshape(rows, last_dim)
        if self.use_weight:
            weight = as_dtype(self.weight, x_arr.dtype)
        else:
            weight = mx.ones((last_dim,), dtype=x_arr.dtype)
        eps = as_dtype(self._eps, mx.float32)
        out_2d, res_2d = self.kernel.apply_with_residual(
            x_2d, r_2d, weight, eps, force_float32=self.force_float32
        )
        return out_2d.reshape(orig_shape), res_2d.reshape(orig_shape)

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

    def __call__(self, x: mx.array, head_major: bool = False) -> mx.array:
        if head_major:
            B, NH, S, DH = x.shape
        else:
            B, S, NH, DH = x.shape
        if NH != self.num_heads or DH != self.head_dim:
            raise ValueError("MultiHeadRMSNormCell received mismatched dimensions")
        x_arr = mx.contiguous(x)
        w = as_dtype(self.weight, x_arr.dtype) if self.use_weight else None
        eps = as_dtype(self.inner._eps, mx.float32)
        return self.inner.kernel.apply_multihead(
            x_arr,
            w,
            eps,
            force_float32=self.inner.force_float32,
            head_major=head_major,
        )


class MultiHeadLayerNormCell(nn.Module):
    """Metal-accelerated multi-head LayerNorm matching upstream xlstm-jax and HF xLSTMMultiHeadLayerNorm.

    Computes exact two-pass mean-centered variance per head in FP32:
      ``y_h = (x_h - mean(x_h)) * rsqrt(var(x_h) + eps) * weight_h``
    and flattens ``[B, NH, S, DH]`` (when ``head_major=True``) or ``[B, S, NH, DH]``
    directly into ``[B, S, NH * DH]`` in a single fused Metal kernel.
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

    def __call__(self, x: mx.array, head_major: bool = False) -> mx.array:
        if head_major:
            B, NH, S, DH = x.shape
        else:
            B, S, NH, DH = x.shape
        if NH != self.num_heads or DH != self.head_dim:
            raise ValueError("MultiHeadLayerNormCell received mismatched dimensions")
        x_arr = mx.contiguous(x)
        w = as_dtype(self.weight, x_arr.dtype) if self.use_weight else None
        eps = as_dtype(self.inner._eps, mx.float32)
        return self.inner.kernel.apply_multihead_layernorm(
            x_arr,
            w,
            eps,
            force_float32=self.inner.force_float32,
            head_major=head_major,
        )


__all__ = [
    'RMSNormMetalKernel',
    'RMSNormCell',
    'MultiHeadRMSNormCell',
    'MultiHeadLayerNormCell',
]
