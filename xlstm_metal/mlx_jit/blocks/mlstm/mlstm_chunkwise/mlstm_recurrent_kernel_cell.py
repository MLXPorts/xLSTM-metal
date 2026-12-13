"""mLSTM Recurrent Kernel Cell – MLX Implementation (Sequential Recurrence)

Overview
--------
The recurrent kernel cell is the **"during"** (recurrence) component of
the mLSTM pipeline using a **step-by-step sequential** strategy. It processes
each timestep one-at-a-time in a loop, maintaining and updating the
recurrent state (C, n, m) at each step.

This mode is primarily used for:
  - Autoregressive generation (one token at a time)
  - Inference with strict memory constraints
  - Debugging / validating chunkwise parallel implementations

Sequential vs Parallel
----------------------
- **Sequential (this cell)**: Processes S timesteps in a loop. O(S) memory,
  O(S · DH_qk · DH_v) compute. No parallelism across time.

- **Parallel (chunkwise cell)**: Processes chunks in parallel. O(S · L) memory,
  O(S · L + S/L · DH_qk · DH_v) compute. High throughput for training/prefill.

When to Use Sequential
-----------------------
- **Generation**: After initial prompt processing, generate one token at a
  time. Sequential mode uses constant memory per step.
- **Low memory**: When batch size * sequence length * hidden dims exceeds
  available memory.
- **Debugging**: Sequential loop is easier to trace and validate.

State Update Equations
----------------------
For each timestep t = 0..S-1:
  1. Stabilized gating:
       f_log = -log(1 + exp(-f_t))   # log(sigmoid(f_t))
       m_t = max(f_log + m_{t-1}, i_t)
       f_gate = exp(f_log + m_{t-1} - m_t)
       i_gate = exp(i_t - m_t)

  2. State updates (per head, matrix-valued):
       C_t = f_gate * C_{t-1} + i_gate * (k_t ⊗ v_t)
       n_t = f_gate * n_{t-1} + i_gate * k_t
       m_t already computed above

  3. Output computation:
       q_scaled = q_t / sqrt(DH_qk)
       h_num = sum_over_qk( C_t * q_scaled )
       h_den = max(|q_scaled · n_t|, exp(-m_t)) + eps
       h_t = h_num / h_den

State Structure
---------------
State tuple = (C, n, m):
  C : [B, NH, DH_qk, DH_v]  matrix-memory (rank-1 outer product accumulator)
  n : [B, NH, DH_qk]        normalizer vector (for stable denominator)
  m : [B, NH]               scalar log-stabilizer (prevents exp overflow)

Why Matrix Memory?
------------------
Unlike scalar LSTM (sLSTM) which stores per-feature scalars, mLSTM stores
a DH_qk × DH_v matrix C per head. This allows content-based addressing:
  h_t ∝ C_t @ q_t
The query q_t acts as a "key" to retrieve relevant information from memory,
similar to attention but with recurrent accumulation.

Numerical Stability
-------------------
- Forget/input gates use log-space (softplus trick) to avoid exp(large).
- Stabilizer m_t keeps denominators well-scaled across long sequences.
- Mixed precision: compute in `compute_dtype`, store state in `state_dtype`.

Parity
------
Logic mirrors torch-native `mLSTMRecurrentKernelCell` for cross-backend testing.
"""

from __future__ import annotations
from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from xlstm_metal.mlx_jit.utils.dtype_utils import as_dtype

_DTYPE_TO_METAL = {
    mx.float32: "float",
    mx.float16: "half",
    mx.bfloat16: "bfloat",
}

_RECURRENT_LOOP_HEADER = """#include <metal_stdlib>
using namespace metal;

inline float log1p_small_f(float x) {
    // 4-term Horner polynomial for x in [0, 1e-2): max rel err <= 3.6e-8 in FP32,
    // eliminating the 16.9% cancellation error of log(1 + exp(-15)) under fast-math.
    return (x < 1e-2f)
        ? (x * (1.0f + x * (-0.5f + x * (0.333333343f - 0.25f * x))))
        : log(1.0f + x);
}

inline float logsigmoid_f(float x) {
    return (x >= 0.0f) ? (-log1p_small_f(exp(-x))) : (x - log1p_small_f(exp(x)));
}
"""

_RECURRENT_LOOP_CACHE: dict[tuple, mx.fast.metal_kernel] = {}
_RECURRENT_PREPASS_CACHE: dict[tuple, mx.fast.metal_kernel] = {}
_RECURRENT_CONLY_CACHE: dict[tuple, mx.fast.metal_kernel] = {}


def _get_recurrent_prepass_kernel(
    in_t: str,
    state_t: str,
    dhqk: int,
    use_init: int,
) -> mx.fast.metal_kernel:
    key = (in_t, state_t, dhqk, use_init)
    cached = _RECURRENT_PREPASS_CACHE.get(key)
    if cached is not None:
        return cached

    r_per_lane = (dhqk + 31) // 32
    if use_init:
        m_init_expr = "float(m_in[bh])"
        n_init_body = """
    for (uint ri = 0u; ri < R_PER_LANE; ++ri) {
        uint r = lane + ri * 32u;
        n_reg[ri] = (r < DHQK) ? float(n_in[n_out_off + r]) : 0.0f;
    }"""
        input_names = ["q", "k", "i_preact", "f_preact", "n_in", "m_in", "params", "scalar_params"]
    else:
        m_init_expr = "0.0f"
        n_init_body = """
    for (uint ri = 0u; ri < R_PER_LANE; ++ri) {
        n_reg[ri] = 0.0f;
    }"""
        input_names = ["q", "k", "i_preact", "f_preact", "params", "scalar_params"]

    src = f"""
    const uint S = params[0];
    const float eps = scalar_params[0];
    const uint DHQK = {dhqk}u;
    const uint R_PER_LANE = {r_per_lane}u;

    uint bh = threadgroup_position_in_grid.x;
    uint lane = thread_position_in_threadgroup.x;
    const float qk_scale = rsqrt(float(DHQK));

    const uint qk_bh_off = bh * S * DHQK;
    const uint g_bh_off = bh * S;
    const uint n_out_off = bh * DHQK;

    float n_reg[R_PER_LANE];
    float m_reg = {m_init_expr};
    {n_init_body}

    for (uint t = 0u; t < S; ++t) {{
        float i_t = float(i_preact[g_bh_off + t]);
        float f_t = float(f_preact[g_bh_off + t]);
        float f_log = logsigmoid_f(f_t);
        float m_new = fmax(f_log + m_reg, i_t);
        float f_gate = exp(f_log + m_reg - m_new);
        float i_gate = exp(i_t - m_new);
        m_reg = m_new;

        float qn_acc = 0.0f;
        for (uint ri = 0u; ri < R_PER_LANE; ++ri) {{
            uint r = lane + ri * 32u;
            if (r < DHQK) {{
                float q_val = float(q[qk_bh_off + t * DHQK + r]) * qk_scale;
                float k_val = float(k[qk_bh_off + t * DHQK + r]);
                float nr = f_gate * n_reg[ri] + i_gate * k_val;
                n_reg[ri] = nr;
                qn_acc += q_val * nr;
            }}
        }}
        float qn_dot = simd_sum(qn_acc);
        if (lane == 0u) {{
            denom_out[g_bh_off + t] = fmax(fabs(qn_dot), exp(-m_reg)) + eps;
            f_gates[g_bh_off + t] = f_gate;
            i_gates[g_bh_off + t] = i_gate;
        }}
    }}

    for (uint ri = 0u; ri < R_PER_LANE; ++ri) {{
        uint r = lane + ri * 32u;
        if (r < DHQK) {{
            n_out[n_out_off + r] = {state_t}(n_reg[ri]);
        }}
    }}
    if (lane == 0u) {{
        m_out[bh] = {state_t}(m_reg);
    }}
    """
    kernel = mx.fast.metal_kernel(
        name=f"mlstm_rec_pre_{in_t}_{state_t}_{dhqk}_i{use_init}",
        input_names=input_names,
        output_names=["denom_out", "f_gates", "i_gates", "n_out", "m_out"],
        header=_RECURRENT_LOOP_HEADER,
        source=src,
    )
    _RECURRENT_PREPASS_CACHE[key] = kernel
    return kernel


def _get_recurrent_conly_kernel(
    in_t: str,
    state_t: str,
    dhqk: int,
    dhhv: int,
    v_strip: int,
    use_init: int,
) -> mx.fast.metal_kernel:
    key = (in_t, state_t, dhqk, dhhv, v_strip, use_init)
    cached = _RECURRENT_CONLY_CACHE.get(key)
    if cached is not None:
        return cached

    r_per_lane = (dhqk + 31) // 32
    if use_init:
        c_init_body = """
    for (uint ri = 0u; ri < R_PER_LANE; ++ri) {
        uint r = lane + ri * 32u;
        if (r < DHQK) {
            for (uint vi = 0u; vi < V_STRIP; ++vi) {
                c_reg[ri][vi] = float(c_in[c_out_off + r * DHHV + c0 + vi]);
            }
        }
    }"""
        input_names = ["q", "k", "v", "c_in", "denom_in", "f_gates", "i_gates", "params"]
    else:
        c_init_body = """
    for (uint ri = 0u; ri < R_PER_LANE; ++ri) {
        for (uint vi = 0u; vi < V_STRIP; ++vi) {
            c_reg[ri][vi] = 0.0f;
        }
    }"""
        input_names = ["q", "k", "v", "denom_in", "f_gates", "i_gates", "params"]

    src = f"""
    const uint S = params[0];
    const uint DHQK = {dhqk}u;
    const uint DHHV = {dhhv}u;
    const uint R_PER_LANE = {r_per_lane}u;
    const uint V_STRIP = {v_strip}u;

    uint strip_idx = threadgroup_position_in_grid.x;
    uint bh = threadgroup_position_in_grid.y;
    uint lane = thread_position_in_threadgroup.x;
    uint c0 = strip_idx * V_STRIP;

    const uint qk_bh_off = bh * S * DHQK;
    const uint v_bh_off  = bh * S * DHHV;
    const uint g_bh_off  = bh * S;
    const uint c_out_off = bh * DHQK * DHHV;

    float c_reg[R_PER_LANE][V_STRIP];
    {c_init_body}

    const float qk_scale = rsqrt(float(DHQK));

    for (uint t = 0u; t < S; ++t) {{
        float f_gate = f_gates[g_bh_off + t];
        float i_gate = i_gates[g_bh_off + t];
        float denom = denom_in[g_bh_off + t];

        float v_t[V_STRIP];
        float h_num[V_STRIP];
        for (uint vi = 0u; vi < V_STRIP; ++vi) {{
            v_t[vi] = float(v[v_bh_off + t * DHHV + c0 + vi]);
            h_num[vi] = 0.0f;
        }}

        for (uint ri = 0u; ri < R_PER_LANE; ++ri) {{
            uint r = lane + ri * 32u;
            if (r < DHQK) {{
                float q_val = float(q[qk_bh_off + t * DHQK + r]) * qk_scale;
                float ik = i_gate * float(k[qk_bh_off + t * DHQK + r]);
                for (uint vi = 0u; vi < V_STRIP; ++vi) {{
                    float cv = f_gate * c_reg[ri][vi] + ik * v_t[vi];
                    c_reg[ri][vi] = cv;
                    h_num[vi] += q_val * cv;
                }}
            }}
        }}

        for (uint vi = 0u; vi < V_STRIP; ++vi) {{
            float hs = simd_sum(h_num[vi]);
            if (lane == 0u) {{
                h_out[v_bh_off + t * DHHV + c0 + vi] = {in_t}(hs / denom);
            }}
        }}
    }}

    for (uint ri = 0u; ri < R_PER_LANE; ++ri) {{
        uint r = lane + ri * 32u;
        if (r < DHQK) {{
            for (uint vi = 0u; vi < V_STRIP; ++vi) {{
                c_out[c_out_off + r * DHHV + c0 + vi] = {state_t}(c_reg[ri][vi]);
            }}
        }}
    }}
    """
    kernel = mx.fast.metal_kernel(
        name=f"mlstm_rec_conly_{in_t}_{state_t}_{dhqk}_{dhhv}_vs{v_strip}_i{use_init}",
        input_names=input_names,
        output_names=["h_out", "c_out"],
        header=_RECURRENT_LOOP_HEADER,
        source=src,
    )
    _RECURRENT_CONLY_CACHE[key] = kernel
    return kernel


def _choose_v_strip(dhqk: int, dhhv: int) -> int:
    r_per_lane = (dhqk + 31) // 32
    preferred = (4, 2, 1) if r_per_lane >= 4 else (8, 4, 2, 1)
    for vs in preferred:
        if vs <= dhhv and dhhv % vs == 0:
            return vs
    return 1


def _get_recurrent_loop_kernel(
    in_t: str,
    state_t: str,
    dhqk: int,
    dhhv: int,
    v_strip: int,
    use_init: int,
) -> mx.fast.metal_kernel:
    key = (in_t, state_t, dhqk, dhhv, v_strip, use_init)
    cached = _RECURRENT_LOOP_CACHE.get(key)
    if cached is not None:
        return cached

    r_per_lane = (dhqk + 31) // 32
    m_init_expr = "float(m_in[bh])" if use_init else "0.0f"
    if use_init:
        init_body = f"""
    const uint c_bh_off = bh * DHQK * DHHV;
    const uint n_bh_off = bh * DHQK;
    for (uint ri = 0u; ri < R_PER_LANE; ++ri) {{
        uint r = lane + ri * 32u;
        if (r < DHQK) {{
            n_reg[ri] = float(n_in[n_bh_off + r]);
            for (uint vi = 0u; vi < V_STRIP; ++vi) {{
                c_reg[ri][vi] = float(c_in[c_bh_off + r * DHHV + c0 + vi]);
            }}
        }} else {{
            n_reg[ri] = 0.0f;
            for (uint vi = 0u; vi < V_STRIP; ++vi) {{
                c_reg[ri][vi] = 0.0f;
            }}
        }}
    }}"""
        input_names = ["q", "k", "v", "i_preact", "f_preact", "c_in", "n_in", "m_in", "params", "scalar_params"]
    else:
        init_body = """
    for (uint ri = 0u; ri < R_PER_LANE; ++ri) {
        n_reg[ri] = 0.0f;
        for (uint vi = 0u; vi < V_STRIP; ++vi) {
            c_reg[ri][vi] = 0.0f;
        }
    }"""
        input_names = ["q", "k", "v", "i_preact", "f_preact", "params", "scalar_params"]

    src = f"""
    const uint S = params[0];
    const float eps = scalar_params[0];
    const uint DHQK = {dhqk}u;
    const uint DHHV = {dhhv}u;
    const uint R_PER_LANE = {r_per_lane}u;
    const uint V_STRIP = {v_strip}u;

    uint strip_idx = threadgroup_position_in_grid.x;
    uint bh = threadgroup_position_in_grid.y;
    uint lane = thread_position_in_threadgroup.x;
    uint c0 = strip_idx * V_STRIP;

    const uint qk_bh_off = bh * S * DHQK;
    const uint v_bh_off  = bh * S * DHHV;
    const uint g_bh_off  = bh * S;
    const uint c_out_off = bh * DHQK * DHHV;
    const uint n_out_off = bh * DHQK;

    float c_reg[R_PER_LANE][V_STRIP];
    float n_reg[R_PER_LANE];
    float m_reg = {m_init_expr};
    {init_body}

    const float qk_scale = rsqrt(float(DHQK));

    for (uint t = 0u; t < S; ++t) {{
        float i_t = float(i_preact[g_bh_off + t]);
        float f_t = float(f_preact[g_bh_off + t]);
        float f_log = logsigmoid_f(f_t);
        float m_new = fmax(f_log + m_reg, i_t);
        float f_gate = exp(f_log + m_reg - m_new);
        float i_gate = exp(i_t - m_new);
        m_reg = m_new;

        float v_t[V_STRIP];
        for (uint vi = 0u; vi < V_STRIP; ++vi) {{
            v_t[vi] = float(v[v_bh_off + t * DHHV + c0 + vi]);
        }}

        float qn_acc = 0.0f;
        float h_num[V_STRIP];
        for (uint vi = 0u; vi < V_STRIP; ++vi) {{
            h_num[vi] = 0.0f;
        }}

        for (uint ri = 0u; ri < R_PER_LANE; ++ri) {{
            uint r = lane + ri * 32u;
            if (r < DHQK) {{
                float q_val = float(q[qk_bh_off + t * DHQK + r]) * qk_scale;
                float k_val = float(k[qk_bh_off + t * DHQK + r]);
                float nr = f_gate * n_reg[ri] + i_gate * k_val;
                n_reg[ri] = nr;
                qn_acc += q_val * nr;
                float ik = i_gate * k_val;
                for (uint vi = 0u; vi < V_STRIP; ++vi) {{
                    float cv = f_gate * c_reg[ri][vi] + ik * v_t[vi];
                    c_reg[ri][vi] = cv;
                    h_num[vi] += q_val * cv;
                }}
            }}
        }}

        float qn_dot = simd_sum(qn_acc);
        float denom = fmax(fabs(qn_dot), exp(-m_reg)) + eps;
        for (uint vi = 0u; vi < V_STRIP; ++vi) {{
            float hs = simd_sum(h_num[vi]);
            if (lane == 0u) {{
                h_out[v_bh_off + t * DHHV + c0 + vi] = {in_t}(hs / denom);
            }}
        }}
    }}

    for (uint ri = 0u; ri < R_PER_LANE; ++ri) {{
        uint r = lane + ri * 32u;
        if (r < DHQK) {{
            for (uint vi = 0u; vi < V_STRIP; ++vi) {{
                c_out[c_out_off + r * DHHV + c0 + vi] = {state_t}(c_reg[ri][vi]);
            }}
            if (strip_idx == 0u) {{
                n_out[n_out_off + r] = {state_t}(n_reg[ri]);
            }}
        }}
    }}
    if (strip_idx == 0u && lane == 0u) {{
        m_out[bh] = {state_t}(m_reg);
    }}
    """

    kernel = mx.fast.metal_kernel(
        name=f"mlstm_rec_loop_{in_t}_{state_t}_{dhqk}_{dhhv}_vs{v_strip}_i{use_init}",
        input_names=input_names,
        output_names=["h_out", "c_out", "n_out", "m_out"],
        header=_RECURRENT_LOOP_HEADER,
        source=src,
    )
    _RECURRENT_LOOP_CACHE[key] = kernel
    return kernel


def mlstm_recurrent_step_loop_metal(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    i_preact: mx.array,
    f_preact: mx.array,
    state: Optional[Tuple[mx.array, mx.array, mx.array]] = None,
    eps: float = 1e-6,
    state_dtype: Optional[mx.Dtype] = None,
    split_denom: bool = False,
) -> Tuple[mx.array, Tuple[mx.array, mx.array, mx.array]]:
    """Fused register-resident Metal kernel for sequential mLSTM recurrence (S >= 1).

    Defaults to the single-kernel fused path (``split_denom=False``): on Apple
    Silicon GPUs, recomputing ``n`` inside each ``C``-strip threadgroup avoids
    an 8-TG serial pre-pass barrier and beats the two-kernel split across the
    full tail range ``S = 1..63`` (e.g. ``0.436 ms`` vs ``0.601 ms`` at
    ``S = 63`` on M3 Ultra). ``split_denom=True`` remains selectable as a
    bit-exact A/B option implementing FlashKern's 1-TG-per-head ``denom[S]``
    pre-pass + ``C``-only strip loop.
    """
    q = mx.contiguous(q)
    k = mx.contiguous(k)
    v = mx.contiguous(v)
    i_preact = mx.contiguous(i_preact)
    f_preact = mx.contiguous(f_preact)

    B, NH, S, DHQK = q.shape
    DHHV = v.shape[3]
    in_dtype = q.dtype
    st_dtype = state_dtype or in_dtype

    in_t = _DTYPE_TO_METAL[in_dtype]
    state_t = _DTYPE_TO_METAL[st_dtype]

    if state is not None and state[0] is not None:
        c_in = mx.contiguous(as_dtype(state[0], st_dtype))
        n_in = mx.contiguous(as_dtype(state[1], st_dtype))
        m_in = mx.contiguous(as_dtype(state[2], st_dtype))
        use_init = 1
    else:
        c_in = n_in = m_in = None
        use_init = 0

    if S == 0:
        h_empty = mx.zeros((B, NH, 0, DHHV), dtype=in_dtype)
        if use_init:
            return h_empty, (c_in, n_in, m_in)
        return h_empty, (
            mx.zeros((B, NH, DHQK, DHHV), dtype=st_dtype),
            mx.zeros((B, NH, DHQK), dtype=st_dtype),
            mx.zeros((B, NH), dtype=st_dtype),
        )

    v_strip = _choose_v_strip(DHQK, DHHV)
    num_strips = DHHV // v_strip
    params = mx.array([S], dtype=mx.uint32)
    scalar_params = mx.array([float(eps)], dtype=mx.float32)

    if split_denom:
        k_pre = _get_recurrent_prepass_kernel(in_t, state_t, DHQK, use_init)
        k_c = _get_recurrent_conly_kernel(in_t, state_t, DHQK, DHHV, v_strip, use_init)
        pre_inputs = (
            [q, k, i_preact, f_preact, n_in, m_in, params, scalar_params]
            if use_init
            else [q, k, i_preact, f_preact, params, scalar_params]
        )
        denom_out, f_gates, i_gates, n_out, m_out = k_pre(
            inputs=pre_inputs,
            output_shapes=[(B, NH, S), (B, NH, S), (B, NH, S), (B, NH, DHQK), (B, NH)],
            output_dtypes=[mx.float32, mx.float32, mx.float32, st_dtype, st_dtype],
            grid=(32 * B * NH, 1, 1),
            threadgroup=(32, 1, 1),
        )
        c_inputs = (
            [q, k, v, c_in, denom_out, f_gates, i_gates, params]
            if use_init
            else [q, k, v, denom_out, f_gates, i_gates, params]
        )
        h_out, c_out = k_c(
            inputs=c_inputs,
            output_shapes=[(B, NH, S, DHHV), (B, NH, DHQK, DHHV)],
            output_dtypes=[in_dtype, st_dtype],
            grid=(32 * num_strips, B * NH, 1),
            threadgroup=(32, 1, 1),
        )
        return h_out, (c_out, n_out, m_out)

    kernel = _get_recurrent_loop_kernel(in_t, state_t, DHQK, DHHV, v_strip, use_init)
    inputs = (
        [q, k, v, i_preact, f_preact, c_in, n_in, m_in, params, scalar_params]
        if use_init
        else [q, k, v, i_preact, f_preact, params, scalar_params]
    )
    h_out, c_out, n_out, m_out = kernel(
        inputs=inputs,
        output_shapes=[(B, NH, S, DHHV), (B, NH, DHQK, DHHV), (B, NH, DHQK), (B, NH)],
        output_dtypes=[in_dtype, st_dtype, st_dtype, st_dtype],
        grid=(32 * num_strips, B * NH, 1),
        threadgroup=(32, 1, 1),
    )
    return h_out, (c_out, n_out, m_out)


class mLSTMRecurrentKernelCell(nn.Module):
    """Sequential step-by-step recurrence kernel for mLSTM (no projections).

    Parameters
    ----------
    num_heads : int
        Number of attention heads (NH).
    qk_dim_per_head : int
        Query/key dimension per head.
    v_dim_per_head : int
        Value dimension per head.
    eps : float, default 1e-6
        Numerical stability epsilon.
    compute_dtype : mx.Dtype, default mx.float32
        Dtype for forward pass activations.
    state_dtype : mx.Dtype, default mx.float32
        Dtype for recurrent state storage (C, n, m).

    Returns (forward)
    -----------------
    h : mx.array [B, NH, S, DH_v]
        Hidden states for all timesteps (stacked from loop).
    new_state : (C, n, m)
        Final recurrent state after processing all S steps.
    """

    def __init__(
            self,
            num_heads: int,
            qk_dim_per_head: int,
            v_dim_per_head: int,
            eps: float = 1e-6,
            compute_dtype: mx.Dtype = mx.float32,
            state_dtype: mx.Dtype = mx.float32,
            backend: str = "metal",
    ):
        super().__init__()

        if backend not in ("metal", "mlx"):
            raise ValueError(f"Unsupported backend '{backend}'; expected 'metal' or 'mlx'")

        self.num_heads = num_heads
        self.qk_dim_per_head = qk_dim_per_head
        self.v_dim_per_head = v_dim_per_head
        self.eps = eps
        self.compute_dtype = compute_dtype
        self.state_dtype = state_dtype
        self.backend = backend

    def __call__(
            self,
            q: mx.array,
            k: mx.array,
            v: mx.array,
            i_preact: mx.array,
            f_preact: mx.array,
            state: Optional[Tuple[mx.array, mx.array, mx.array]] = None
    ) -> Tuple[mx.array, Tuple[mx.array, mx.array, mx.array]]:  # noqa: D401
        """Execute sequential mLSTM recurrence (loop over timesteps).

        Parameters
        ----------
        q : mx.array [B, NH, S, DH_qk]
            Query projections.
        k : mx.array [B, NH, S, DH_qk]
            Key projections.
        v : mx.array [B, NH, S, DH_v]
            Value projections.
        i_preact : mx.array [B, NH, S]
            Input gate preactivations.
        f_preact : mx.array [B, NH, S]
            Forget gate preactivations.
        state : tuple | None
            Previous recurrent state (C, n, m) or None for initialization.

        Returns
        -------
        h : mx.array [B, NH, S, DH_v]
            Hidden states computed sequentially for all S timesteps.
        new_state : (C, n, m)
            Final recurrent state after step S-1.
        """
        q = as_dtype(q, self.compute_dtype)
        k = as_dtype(k, self.compute_dtype)
        v = as_dtype(v, self.compute_dtype)
        i_preact = as_dtype(i_preact, self.compute_dtype)
        f_preact = as_dtype(f_preact, self.compute_dtype)

        if self.backend == "metal":
            return mlstm_recurrent_step_loop_metal(
                q=q,
                k=k,
                v=v,
                i_preact=i_preact,
                f_preact=f_preact,
                state=state,
                eps=self.eps,
                state_dtype=self.state_dtype,
            )

        B, NH, S, DH_qk = q.shape
        DH_v = v.shape[-1]

        # Initialize state
        if state is None:
            C = mx.zeros((B, NH, DH_qk, DH_v), dtype=self.state_dtype)
            n = mx.zeros((B, NH, DH_qk), dtype=self.state_dtype)
            m = mx.zeros((B, NH), dtype=self.state_dtype)
        else:
            C, n, m = state
            C = as_dtype(C, self.state_dtype)
            n = as_dtype(n, self.state_dtype)
            m = as_dtype(m, self.state_dtype)

        # Sequential processing
        h_list = []

        eps_tensor = mx.array(self.eps, dtype=self.compute_dtype)
        zero_tensor = mx.array(0.0, dtype=self.compute_dtype)

        for t in range(S):
            # Extract timestep
            q_t = q[:, :, t, :]  # [B, NH, DH_qk]
            k_t = k[:, :, t, :]  # [B, NH, DH_qk]
            v_t = v[:, :, t, :]  # [B, NH, DH_v]
            i_t = i_preact[:, :, t]  # [B, NH]
            f_t = f_preact[:, :, t]  # [B, NH]

            # Stabilized exponential gates (stable two-branch logsigmoid)
            # m_t = max(f_log + m_{t-1}, i_t)
            f_log = mx.negative(mx.logaddexp(zero_tensor, mx.negative(f_t)))
            m_new = mx.maximum(mx.add(f_log, m), i_t)

            # Normalized gates
            f_gate = mx.exp(mx.subtract(mx.add(f_log, m), m_new))  # [B, NH]
            i_gate = mx.exp(mx.subtract(i_t, m_new))  # [B, NH]

            # Update state
            # C_t = f_t * C_{t-1} + i_t * (k_t ⊗ v_t)
            kv_outer = k_t[:, :, :, None] * v_t[:, :, None, :]  # [B, NH, DH_qk, DH_v]
            kv_outer_state = as_dtype(kv_outer, self.state_dtype)
            f_gate_state = as_dtype(f_gate, self.state_dtype)
            i_gate_state = as_dtype(i_gate, self.state_dtype)
            C = f_gate_state[:, :, None, None] * C + i_gate_state[:, :, None, None] * kv_outer_state

            # n_t = f_t * n_{t-1} + i_t * k_t
            k_state = as_dtype(k_t, self.state_dtype)
            n = f_gate_state[:, :, None] * n + i_gate_state[:, :, None] * k_state

            # Update m
            m = as_dtype(m_new, self.state_dtype)

            # Compute output: h_t = (C_t @ q_t) / (|q·n| + exp(-m) + eps)
            q_scaled = q_t * mx.rsqrt(mx.array(self.qk_dim_per_head, dtype=q_t.dtype))

            # Numerator
            C_compute = as_dtype(C, self.compute_dtype)
            h_num = mx.sum(C_compute * q_scaled[:, :, :, None], axis=2)  # [B, NH, DH_v]

            # Denominator
            n_compute = as_dtype(n, self.compute_dtype)
            qn_dot = mx.sum(n_compute * q_scaled, axis=2, keepdims=True)  # [B, NH, 1]
            max_val = mx.exp(mx.negative(as_dtype(m, self.compute_dtype)))[:, :, None]
            h_den = mx.maximum(mx.abs(qn_dot), max_val) + eps_tensor

            h_t = h_num / h_den  # [B, NH, DH_v]
            h_list.append(h_t)

        # Stack outputs
        h = mx.stack(h_list, axis=2)  # [B, NH, S, DH_v]

        # Final state
        new_state = (C, n, m)

        return h, new_state


__all__ = ['mLSTMRecurrentKernelCell', 'mlstm_recurrent_step_loop_metal']
