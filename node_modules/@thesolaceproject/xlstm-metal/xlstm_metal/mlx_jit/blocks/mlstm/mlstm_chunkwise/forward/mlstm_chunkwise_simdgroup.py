"""Register-resident `simdgroup_matrix<T, 8, 8>` chunkwise forward kernels for mLSTM.

Modeled on PersonaLive's register-resident `simdgroup_matrix` pattern and
adapted for xLSTM's exponential gating (no softmax):

1. `mlstm_chunkwise_recurrent_fw_C_simdgroup`:
   - One simdgroup (32 threads) per `(BM, BN)` tile of `(C, n)`.
   - Unrolled named `simdgroup_float8x8` accumulators `c{rm}_{cn}` and `n_acc{rm}`.
   - Hardware-transposed `simdgroup_load(kt, ..., ulong2(0), true)` scaled
     in-register by `vecAbar`, with `simd_shuffle_xor` row sums for `vecN`
     (zero `Kbar`/`V` threadgroup memory).
2. `mlstm_chunkwise_parallel_fw_Hintra_simdgroup`:
   - One simdgroup (32 threads) per `(TM, BN)` output tile.
   - All `Q@C_k`, `Q@K^T`, causal gate decay `D`, normalizer `n`, and `P@V`
     fragments remain in `simdgroup_float8x8` registers with `simd_shuffle_xor`
     reductions across the 4 lanes holding each fragment row.
"""

from __future__ import annotations

from typing import Optional, Tuple

import mlx.core as mx

from xlstm_metal.mlx_jit.utils.dtype_utils import as_dtype

_SG_HEADER = """#include <metal_stdlib>
#include <metal_simdgroup_matrix>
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

_DTYPE_MAP = {
    mx.float32: "float",
    mx.float16: "half",
}

_REC_CACHE: dict[tuple, mx.fast.metal_kernel] = {}
_PAR_CACHE: dict[tuple, mx.fast.metal_kernel] = {}


def _largest_dividing(candidates: tuple[int, ...], dim: int) -> int:
    for c in candidates:
        if c <= dim and dim % c == 0:
            return c
    raise ValueError(f"Dimension {dim} must be a multiple of 8 for simdgroup_matrix kernels")


def select_sg_recurrent_tile(
    dhqk: int,
    dhhv: int,
    bm: Optional[int] = None,
    bn: Optional[int] = None,
) -> Tuple[int, int]:
    if bm is not None:
        bm_val = bm
    elif dhqk >= 256:
        bm_val = _largest_dividing((32, 16, 8), dhqk)
    else:
        bm_val = _largest_dividing((16, 8), dhqk)
    bn_val = bn if bn is not None else _largest_dividing((32, 16, 8), dhhv)
    if dhqk % bm_val or dhhv % bn_val or bm_val % 8 or bn_val % 8:
        raise ValueError(f"BM={bm_val}, BN={bn_val} must be multiples of 8 dividing DHQK={dhqk}, DHHV={dhhv}")
    return bm_val, bn_val


def select_sg_parallel_tile(
    L: int,
    dhqk: int,
    dhhv: int,
    dtype: mx.Dtype,
    tm: Optional[int] = None,
    kb: Optional[int] = None,
    bn: Optional[int] = None,
) -> Tuple[int, int, int]:
    if tm is not None:
        tm_val = tm
    elif dhqk >= 256:
        tm_val = _largest_dividing((8,), L)
    elif dtype == mx.float16 or dhqk <= 64:
        tm_val = _largest_dividing((16, 8), L)
    else:
        tm_val = _largest_dividing((16, 8), L)

    kb_val = kb if kb is not None else _largest_dividing((32, 16, 8), L)
    bn_val = bn if bn is not None else _largest_dividing((32, 16, 8), dhhv)
    if L % tm_val or L % kb_val or dhhv % bn_val or tm_val % 8 or kb_val % 8 or bn_val % 8:
        raise ValueError(f"TM={tm_val}, KB={kb_val}, BN={bn_val} must be multiples of 8 dividing L={L}, DHHV={dhhv}")
    if tm_val % kb_val and kb_val % tm_val:
        raise ValueError(f"TM={tm_val} and KB={kb_val} must align at chunk diagonals")
    return tm_val, kb_val, bn_val


def _get_recurrent_kernel(
    in_t: str,
    state_t: str,
    L: int,
    dhqk: int,
    dhhv: int,
    bm: int,
    bn: int,
    save_stride: int,
    use_init: int,
    emit_vecb: int = 0,
) -> mx.fast.metal_kernel:
    key = (in_t, state_t, L, dhqk, dhhv, bm, bn, save_stride, use_init, emit_vecb)
    cached = _REC_CACHE.get(key)
    if cached is not None:
        return cached

    rm_tiles = bm // 8
    cn_tiles = bn // 8

    # Accumulator declarations & initial state load
    c_decl = []
    n_decl = []
    for rm in range(rm_tiles):
        if use_init:
            n_decl.append(
                f"    float n_acc{rm} = float(vecN_initial[bh * DHQK + row0 + {rm * 8}u + r_in_tile]);"
            )
        else:
            n_decl.append(f"    float n_acc{rm} = 0.0f;")
        for cn in range(cn_tiles):
            if use_init:
                if state_t == "float":
                    c_decl.append(
                        f"    simdgroup_float8x8 c{rm}_{cn};\n"
                        f"    simdgroup_load(c{rm}_{cn}, matC_initial + bh * DHQK * DHHV + (row0 + {rm * 8}u) * DHHV + col0 + {cn * 8}u, DHHV);"
                    )
                else:
                    c_decl.append(
                        f"    simdgroup_{state_t}8x8 c_init_{rm}_{cn};\n"
                        f"    simdgroup_load(c_init_{rm}_{cn}, matC_initial + bh * DHQK * DHHV + (row0 + {rm * 8}u) * DHHV + col0 + {cn * 8}u, DHHV);\n"
                        f"    simdgroup_float8x8 c{rm}_{cn};\n"
                        f"    c{rm}_{cn}.thread_elements()[0] = float(c_init_{rm}_{cn}.thread_elements()[0]);\n"
                        f"    c{rm}_{cn}.thread_elements()[1] = float(c_init_{rm}_{cn}.thread_elements()[1]);"
                    )
            else:
                c_decl.append(
                    f"    simdgroup_float8x8 c{rm}_{cn} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"
                )

    def make_save_block(idx_expr: str) -> str:
        lines = []
        for rm in range(rm_tiles):
            lines.append(
                f"        if (idx_bn == 0u && c0_in_tile == 0u) {{\n"
                f"            vecN_states[bh * num_saved * DHQK + ({idx_expr}) * DHQK + row0 + {rm * 8}u + r_in_tile] = {state_t}(n_acc{rm});\n"
                f"        }}"
            )
            for cn in range(cn_tiles):
                dst_ptr = f"matC_states + (bh * num_saved + ({idx_expr})) * DHQK * DHHV + (row0 + {rm * 8}u) * DHHV + col0 + {cn * 8}u"
                if state_t == "float":
                    lines.append(f"        simdgroup_store(c{rm}_{cn}, {dst_ptr}, DHHV);")
                else:
                    lines.append(
                        f"        {{\n"
                        f"            simdgroup_{state_t}8x8 cs;\n"
                        f"            cs.thread_elements()[0] = {state_t}(c{rm}_{cn}.thread_elements()[0]);\n"
                        f"            cs.thread_elements()[1] = {state_t}(c{rm}_{cn}.thread_elements()[1]);\n"
                        f"            simdgroup_store(cs, {dst_ptr}, DHHV);\n"
                        f"        }}"
                    )
        lines.append(
            f"        if (idx_bm == 0u && idx_bn == 0u && lane == 0u) {{\n"
            f"            scaMinter_states[bh * num_saved + ({idx_expr})] = {state_t}(m_curr);\n"
            f"        }}"
        )
        return "\n".join(lines)

    rescale_lines = []
    for rm in range(rm_tiles):
        rescale_lines.append(f"        n_acc{rm} *= gbar;")
        for cn in range(cn_tiles):
            rescale_lines.append(
                f"        c{rm}_{cn}.thread_elements()[0] *= gbar;\n"
                f"        c{rm}_{cn}.thread_elements()[1] *= gbar;"
            )

    mac_lines = [
        "        for (uint t0 = 0u; t0 < L; t0 += 8u) {",
        "            float a0 = tg_abar[t0 + c0_in_tile];",
        "            float a1 = tg_abar[t0 + c1_in_tile];",
    ]
    for cn in range(cn_tiles):
        mac_lines.append(
            f"            simdgroup_{in_t}8x8 vt{cn};\n"
            f"            simdgroup_load(vt{cn}, matV + (bh * S + k * L + t0) * DHHV + col0 + {cn * 8}u, DHHV);"
        )
    for rm in range(rm_tiles):
        mac_lines.append(
            f"            simdgroup_{in_t}8x8 kt{rm};\n"
            f"            simdgroup_load(kt{rm}, matK + (bh * S + k * L + t0) * DHQK + row0 + {rm * 8}u, DHQK, ulong2(0), true);\n"
            f"            kt{rm}.thread_elements()[0] = {in_t}(float(kt{rm}.thread_elements()[0]) * a0);\n"
            f"            kt{rm}.thread_elements()[1] = {in_t}(float(kt{rm}.thread_elements()[1]) * a1);\n"
            f"            if (idx_bn == 0u) {{\n"
            f"                float rs = float(kt{rm}.thread_elements()[0]) + float(kt{rm}.thread_elements()[1]);\n"
            f"                rs += simd_shuffle_xor(rs, 1u);\n"
            f"                rs += simd_shuffle_xor(rs, 8u);\n"
            f"                n_acc{rm} += rs;\n"
            f"            }}"
        )
        for cn in range(cn_tiles):
            mac_lines.append(
                f"            simdgroup_multiply_accumulate(c{rm}_{cn}, kt{rm}, vt{cn}, c{rm}_{cn});"
            )
    mac_lines.append("        }")

    if use_init:
        input_names = [
            "matK", "matV", "vecF", "vecI",
            "matC_initial", "vecN_initial", "scaMinter_initial",
            "params",
        ]
        m_init_expr = "float(scaMinter_initial[bh])"
    else:
        input_names = ["matK", "matV", "vecF", "vecI", "params"]
        m_init_expr = "0.0f"

    src = f"""
    const uint S = params[0], NC = params[1];
    const uint DHQK = {dhqk}u, DHHV = {dhhv}u, L = {L}u;
    const uint BM = {bm}u, BN = {bn}u;
    const uint SAVE_STRIDE = {save_stride}u;
    const uint num_saved = NC / SAVE_STRIDE + 1u;

    uint idx_bn = threadgroup_position_in_grid.x;
    uint idx_bm = threadgroup_position_in_grid.y;
    uint bh = threadgroup_position_in_grid.z;
    uint lane = thread_position_in_threadgroup.x;
    uint row0 = idx_bm * BM;
    uint col0 = idx_bn * BN;

    uint r_in_tile  = ((lane >> 4) << 2) | ((lane >> 1) & 3u);
    uint c0_in_tile = (((lane >> 3) & 1u) << 2) | ((lane & 1u) << 1);
    uint c1_in_tile = c0_in_tile + 1u;

    threadgroup float tg_flog[{L}];
    threadgroup float tg_abar[{L}];

    float m_curr = {m_init_expr};
{chr(10).join(n_decl)}
{chr(10).join(c_decl)}

    for (uint k = 0u; k < NC; ++k) {{
        if (k % SAVE_STRIDE == 0u) {{
            uint idx_save = k / SAVE_STRIDE;
{make_save_block("idx_save")}
        }}

        // Pinned Phase 1 reduction tree (32-lane SIMD scan over single-source tg_flog):
        //   1. Compute f_log = logsigmoid_f(vecF) once in parallel across 32 lanes.
        //   2. Forward simd_prefix_inclusive_sum -> vecB_out (written once by tile (0,0)).
        //   3. Reverse simd_prefix_exclusive_sum -> exact tail_sum with zero cancellation.
        uint g_base = bh * S + k * L;
        for (uint i = lane; i < L; i += 32u) {{
            tg_flog[i] = logsigmoid_f(float(vecF[g_base + i]));
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);

        {"" if not emit_vecb else '''if (idx_bm == 0u && idx_bn == 0u) {
            float carry_fwd = 0.0f;
            for (uint blk = 0u; blk < L; blk += 32u) {
                uint idx = blk + lane;
                float val = (idx < L) ? tg_flog[idx] : 0.0f;
                float psum = carry_fwd + simd_prefix_inclusive_sum(val);
                if (idx < L) {
                    vecB_out[g_base + idx] = psum;
                }
                carry_fwd = simd_broadcast(psum, 31u);
            }
        }'''}

        float carry_rev = 0.0f;
        float local_amax = -INFINITY;
        for (int blk = (int)L - 32; blk > -32; blk -= 32) {{
            int idx = blk + (31 - (int)lane);
            bool active = (idx >= 0 && idx < (int)L);
            float val = active ? tg_flog[idx] : 0.0f;
            float esum = carry_rev + simd_prefix_exclusive_sum(val);
            float isum = esum + val;
            if (active) {{
                float a_val = esum + float(vecI[g_base + (uint)idx]);
                tg_abar[idx] = a_val;
                local_amax = fmax(local_amax, a_val);
            }}
            carry_rev = simd_broadcast(isum, 31u);
        }}
        float total_flog = carry_rev;
        float amax = simd_max(local_amax);
        float m_next = fmax(total_flog + m_curr, amax);
        float gbar = exp(total_flog + m_curr - m_next);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = lane; i < L; i += 32u) {{
            tg_abar[i] = exp(tg_abar[i] - m_next);
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);

{chr(10).join(rescale_lines)}
{chr(10).join(mac_lines)}

        m_curr = m_next;
    }}

    if (NC % SAVE_STRIDE == 0u) {{
        uint idx_save = NC / SAVE_STRIDE;
{make_save_block("idx_save")}
    }}
    """

    output_names = (
        ["matC_states", "vecN_states", "scaMinter_states", "vecB_out"]
        if emit_vecb
        else ["matC_states", "vecN_states", "scaMinter_states"]
    )
    kernel = mx.fast.metal_kernel(
        name=f"mlstm_rec_sg_{in_t}_{state_t}_L{L}_Q{dhqk}_V{dhhv}_{bm}x{bn}_s{save_stride}_i{use_init}_b{emit_vecb}",
        input_names=input_names,
        output_names=output_names,
        header=_SG_HEADER,
        source=src,
    )
    _REC_CACHE[key] = kernel
    return kernel


def mlstm_chunkwise_recurrent_fw_C_simdgroup(
    matK: mx.array,
    matV: mx.array,
    vecF: mx.array,
    vecI: mx.array,
    matC_initial: Optional[mx.array],
    vecN_initial: Optional[mx.array],
    scaMinter_initial: Optional[mx.array],
    NC: int,
    L: int,
    save_states_every_nth_chunk: int = 1,
    dbg: Optional[mx.array] = None,
    state_dtype: Optional[mx.Dtype] = None,
    bm: Optional[int] = None,
    bn: Optional[int] = None,
    return_vecB: bool = False,
) -> Tuple[mx.array, ...]:
    """Register-resident `simdgroup_matrix` recurrent inter-chunk forward kernel."""
    matK = mx.contiguous(matK)
    matV = mx.contiguous(matV)
    vecF = mx.contiguous(vecF)
    vecI = mx.contiguous(vecI)

    B, NH, S, DHQK = matK.shape
    DHHV = matV.shape[3]
    in_dtype = matK.dtype
    if in_dtype not in _DTYPE_MAP:
        raise TypeError(f"simdgroup recurrent kernel supports float32/float16, got {in_dtype}")
    st_dtype = state_dtype or in_dtype
    if st_dtype not in _DTYPE_MAP:
        raise TypeError(f"simdgroup recurrent state_dtype supports float32/float16, got {st_dtype}")

    in_t = _DTYPE_MAP[in_dtype]
    state_t = _DTYPE_MAP[st_dtype]
    bm_val, bn_val = select_sg_recurrent_tile(DHQK, DHHV, bm=bm, bn=bn)

    use_init = 1 if matC_initial is not None else 0
    emit_vecb = 1 if return_vecB else 0
    kernel = _get_recurrent_kernel(
        in_t, state_t, L, DHQK, DHHV, bm_val, bn_val,
        save_states_every_nth_chunk, use_init, emit_vecb,
    )

    params = mx.array([S, NC], dtype=mx.uint32)
    if use_init:
        c0 = mx.contiguous(as_dtype(matC_initial, st_dtype))
        n0 = mx.contiguous(as_dtype(vecN_initial, st_dtype))
        m0 = mx.contiguous(as_dtype(scaMinter_initial, st_dtype))
        inputs = [matK, matV, vecF, vecI, c0, n0, m0, params]
    else:
        inputs = [matK, matV, vecF, vecI, params]

    num_saved = NC // save_states_every_nth_chunk + 1
    grid = (32 * (DHHV // bn_val), DHQK // bm_val, B * NH)
    threadgroup = (32, 1, 1)

    output_shapes = [
        (B, NH, num_saved * DHQK, DHHV),
        (B, NH, num_saved * DHQK),
        (B, NH, num_saved),
    ]
    output_dtypes = [st_dtype, st_dtype, st_dtype]
    if return_vecB:
        output_shapes.append((B, NH, NC, L))
        output_dtypes.append(mx.float32)

    outs = kernel(
        inputs=inputs,
        output_shapes=output_shapes,
        output_dtypes=output_dtypes,
        grid=grid,
        threadgroup=threadgroup,
    )
    if return_vecB:
        matC_states, vecN_states, scaMinter_states, vecB = outs
        if dbg is not None:
            return matC_states, vecN_states, scaMinter_states, vecB, mx.zeros((L * 3 + 1,), dtype=dbg.dtype)
        return matC_states, vecN_states, scaMinter_states, vecB
    matC_states, vecN_states, scaMinter_states = outs
    if dbg is not None:
        return matC_states, vecN_states, scaMinter_states, mx.zeros((L * 3 + 1,), dtype=dbg.dtype)
    return matC_states, vecN_states, scaMinter_states


def _get_parallel_kernel(
    T: str,
    C_T: str,
    L: int,
    dhqk: int,
    dhhv: int,
    tm: int,
    kb: int,
    bn: int,
) -> mx.fast.metal_kernel:
    key = (T, C_T, L, dhqk, dhhv, tm, kb, bn)
    cached = _PAR_CACHE.get(key)
    if cached is not None:
        return cached

    rts = tm // 8
    dts_qk = dhqk // 8
    dts_hv = bn // 8
    njt = kb // 8
    hoist_cap = 24 if T == "half" else 12
    hoist_q = (rts * dts_qk) <= hoist_cap

    q_decl = []
    if hoist_q:
        for rt in range(rts):
            for i in range(dts_qk):
                q_decl.append(
                    f"    simdgroup_{T}8x8 q_{rt}_{i};\n"
                    f"    simdgroup_load(q_{rt}_{i}, q_base + (pr + {rt * 8}u) * DHQK + {i * 8}u, DHQK);"
                )
    else:
        q_decl.append(f"    simdgroup_{T}8x8 qt;")

    o_decl = [
        f"    simdgroup_float8x8 o_{rt}_{dt} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"
        for rt in range(rts) for dt in range(dts_hv)
    ]

    # Inter-chunk: o = Q @ C_k, then rescale by bbar_row{rt}.
    # When C_T == float and T == half, widen Q in-register to float so we avoid
    # both a phase-boundary cast copy and FP16 truncation of C_k.
    inter_t = "float" if (T == "float" or C_T == "float") else T
    inter_mac = []
    for i in range(dts_qk):
        for dt in range(dts_hv):
            if C_T == inter_t:
                inter_mac.append(
                    f"        simdgroup_{inter_t}8x8 ct_{i}_{dt};\n"
                    f"        simdgroup_load(ct_{i}_{dt}, c_base + {i * 8}u * DHHV + col0 + {dt * 8}u, DHHV);"
                )
            else:
                inter_mac.append(
                    f"        simdgroup_{C_T}8x8 ct_raw_{i}_{dt};\n"
                    f"        simdgroup_load(ct_raw_{i}_{dt}, c_base + {i * 8}u * DHHV + col0 + {dt * 8}u, DHHV);\n"
                    f"        simdgroup_{inter_t}8x8 ct_{i}_{dt};\n"
                    f"        ct_{i}_{dt}.thread_elements()[0] = {inter_t}(ct_raw_{i}_{dt}.thread_elements()[0]);\n"
                    f"        ct_{i}_{dt}.thread_elements()[1] = {inter_t}(ct_raw_{i}_{dt}.thread_elements()[1]);"
                )
        for rt in range(rts):
            q_expr = f"q_{rt}_{i}" if hoist_q else "qt"
            if not hoist_q:
                inter_mac.append(
                    f"        simdgroup_load(qt, q_base + (pr + {rt * 8}u) * DHQK + {i * 8}u, DHQK);"
                )
            if T == inter_t:
                q_inter_expr = q_expr
            else:
                inter_mac.append(
                    f"        simdgroup_{inter_t}8x8 qf_{rt}_{i};\n"
                    f"        qf_{rt}_{i}.thread_elements()[0] = {inter_t}({q_expr}.thread_elements()[0]);\n"
                    f"        qf_{rt}_{i}.thread_elements()[1] = {inter_t}({q_expr}.thread_elements()[1]);"
                )
                q_inter_expr = f"qf_{rt}_{i}"
            for dt in range(dts_hv):
                inter_mac.append(
                    f"        simdgroup_multiply_accumulate(o_{rt}_{dt}, {q_inter_expr}, ct_{i}_{dt}, o_{rt}_{dt});"
                )
    for rt in range(rts):
        for dt in range(dts_hv):
            inter_mac.append(
                f"    o_{rt}_{dt}.thread_elements()[0] *= bbar_row{rt};\n"
                f"    o_{rt}_{dt}.thread_elements()[1] *= bbar_row{rt};"
            )

    # Intra-chunk loop over j0 = 0 .. pr + TM - 1 step KB
    st_decl = [
        f"        simdgroup_float8x8 st_{rt}_{jj} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"
        for rt in range(rts) for jj in range(njt)
    ] + [f"        simdgroup_{T}8x8 kt_{jj};" for jj in range(njt)]
    s_mac = []
    for i in range(dts_qk):
        for jj in range(njt):
            s_mac.append(
                f"            simdgroup_load(kt_{jj}, k_base + (j0 + {jj * 8}u) * DHQK + {i * 8}u, DHQK, ulong2(0), true);"
            )
        for rt in range(rts):
            q_expr = f"q_{rt}_{i}" if hoist_q else "qt"
            if not hoist_q:
                s_mac.append(
                    f"            simdgroup_load(qt, q_base + (pr + {rt * 8}u) * DHQK + {i * 8}u, DHQK);"
                )
            for jj in range(njt):
                s_mac.append(
                    f"            simdgroup_multiply_accumulate(st_{rt}_{jj}, {q_expr}, kt_{jj}, st_{rt}_{jj});"
                )

    gate_scale_lines = []
    for rt in range(rts):
        gate_scale_lines.append(f"        float rs_{rt} = 0.0f;")
        gate_scale_lines.append(f"        uint row_g_{rt} = pr + {rt * 8}u + r_in_tile;")
        for jj in range(njt):
            gate_scale_lines.append(
                f"        {{\n"
                f"            uint c0g = j0 + {jj * 8}u + c0_in_tile;\n"
                f"            uint c1g = j0 + {jj * 8}u + c1_in_tile;\n"
                f"            float v0 = (c0g <= row_g_{rt}) ? (st_{rt}_{jj}.thread_elements()[0] * qk_scale * exp(u_row{rt} + tg_vgate[c0g])) : 0.0f;\n"
                f"            float v1 = (c1g <= row_g_{rt}) ? (st_{rt}_{jj}.thread_elements()[1] * qk_scale * exp(u_row{rt} + tg_vgate[c1g])) : 0.0f;\n"
                f"            st_{rt}_{jj}.thread_elements()[0] = v0;\n"
                f"            st_{rt}_{jj}.thread_elements()[1] = v1;\n"
                f"            rs_{rt} += v0 + v1;\n"
                f"        }}"
            )
        gate_scale_lines.append(
            f"        rs_{rt} += simd_shuffle_xor(rs_{rt}, 1u);\n"
            f"        rs_{rt} += simd_shuffle_xor(rs_{rt}, 8u);\n"
            f"        n_run{rt} += rs_{rt};"
        )

    pv_mac = []
    for jj in range(njt):
        for dt in range(dts_hv):
            pv_mac.append(
                f"        simdgroup_{T}8x8 vt_{jj}_{dt};\n"
                f"        simdgroup_load(vt_{jj}_{dt}, v_base + (j0 + {jj * 8}u) * DHHV + col0 + {dt * 8}u, DHHV);"
            )
        for rt in range(rts):
            if T == "float":
                p_expr = f"st_{rt}_{jj}"
            else:
                pv_mac.append(
                    f"        simdgroup_{T}8x8 pt_{rt}_{jj};\n"
                    f"        pt_{rt}_{jj}.thread_elements()[0] = {T}(st_{rt}_{jj}.thread_elements()[0]);\n"
                    f"        pt_{rt}_{jj}.thread_elements()[1] = {T}(st_{rt}_{jj}.thread_elements()[1]);"
                )
                p_expr = f"pt_{rt}_{jj}"
            for dt in range(dts_hv):
                pv_mac.append(
                    f"        simdgroup_multiply_accumulate(o_{rt}_{dt}, {p_expr}, vt_{jj}_{dt}, o_{rt}_{dt});"
                )

    finalize_lines = []
    for rt in range(rts):
        finalize_lines.append(
            f"    float nd_{rt} = fmax(fabs(n_run{rt}), exp(-mcomb_row{rt}));\n"
            f"    float inv_{rt} = 1.0f / (nd_{rt} + eps);\n"
            f"    if (idx_bn == 0u && c0_in_tile == 0u) {{\n"
            f"        uint out_idx = bh * S + nc * L + pr + {rt * 8}u + r_in_tile;\n"
            f"        vecNout[out_idx] = nd_{rt};\n"
            f"        vecMout[out_idx] = mcomb_row{rt};\n"
            f"    }}"
        )
        for dt in range(dts_hv):
            dst_ptr = f"h_base + (pr + {rt * 8}u) * DHHV + col0 + {dt * 8}u"
            if T == "float":
                finalize_lines.append(
                    f"    o_{rt}_{dt}.thread_elements()[0] *= inv_{rt};\n"
                    f"    o_{rt}_{dt}.thread_elements()[1] *= inv_{rt};\n"
                    f"    simdgroup_store(o_{rt}_{dt}, {dst_ptr}, DHHV);"
                )
            else:
                finalize_lines.append(
                    f"    {{\n"
                    f"        simdgroup_{T}8x8 oh;\n"
                    f"        oh.thread_elements()[0] = {T}(o_{rt}_{dt}.thread_elements()[0] * inv_{rt});\n"
                    f"        oh.thread_elements()[1] = {T}(o_{rt}_{dt}.thread_elements()[1] * inv_{rt});\n"
                    f"        simdgroup_store(oh, {dst_ptr}, DHHV);\n"
                    f"    }}"
                )

    n_run_init = "\n".join(
        f"    float n_run{rt} = tg_n_inter[{rt * 8}u + r_in_tile] * bbar_row{rt};"
        for rt in range(rts)
    )
    row_regs = "\n".join(
        f"    float u_row{rt} = tg_u[{rt * 8}u + r_in_tile];\n"
        f"    float bbar_row{rt} = tg_bbar[{rt * 8}u + r_in_tile];\n"
        f"    float mcomb_row{rt} = tg_mcomb[{rt * 8}u + r_in_tile];"
        for rt in range(rts)
    )

    src = f"""
    const uint S = params[0], NC = params[1];
    const uint DHQK = {dhqk}u, DHHV = {dhhv}u, L = {L}u;
    const uint TM = {tm}u, KB = {kb}u, BN = {bn}u;
    const float qk_scale = scalar_params[0];
    const float eps = scalar_params[1];

    uint idx_bn = threadgroup_position_in_grid.x;
    uint idx_lq = threadgroup_position_in_grid.y;
    uint idx_nc_bnh = threadgroup_position_in_grid.z;
    uint nc = idx_nc_bnh % NC;
    uint bh = idx_nc_bnh / NC;
    uint pr = idx_lq * TM;
    uint col0 = idx_bn * BN;
    uint lane = thread_position_in_threadgroup.x;

    uint r_in_tile  = ((lane >> 4) << 2) | ((lane >> 1) & 3u);
    uint c0_in_tile = (((lane >> 3) & 1u) << 2) | ((lane & 1u) << 1);
    uint c1_in_tile = c0_in_tile + 1u;

    threadgroup float tg_vgate[{L}];
    threadgroup float tg_u[{tm}];
    threadgroup float tg_bbar[{tm}];
    threadgroup float tg_mcomb[{tm}];
    threadgroup float tg_n_inter[{tm}];

    if (lane == 0u) {{
        float m_k = float(scaMinter_states[bh * (NC + 1u) + nc]);
        uint bi_off = (bh * NC + nc) * L;
        float rmax = -INFINITY;
        for (uint i = 0u; i < L; ++i) {{
            float b_val = float(vecB[bi_off + i]);
            float i_val = float(vecI[bi_off + i]);
            float vg = i_val - b_val;
            tg_vgate[i] = vg;
            rmax = fmax(rmax, vg);
            if (i >= pr && i < pr + TM) {{
                uint lr = i - pr;
                float m_base = fmax(m_k, rmax);
                tg_mcomb[lr] = b_val + m_base;
                tg_u[lr] = -m_base;
                tg_bbar[lr] = exp(m_k - m_base) * qk_scale;
            }}
        }}
    }}
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device const {T}* q_base = matQ + (bh * S + nc * L) * DHQK;
    device const {T}* k_base = matK + (bh * S + nc * L) * DHQK;
    device const {T}* v_base = matV + (bh * S + nc * L) * DHHV;
    device const {C_T}* c_base = matC_states + (bh * (NC + 1u) + nc) * DHQK * DHHV;
    device {T}* h_base = matHout + (bh * S + nc * L) * DHHV;

    uint n_off = (bh * (NC + 1u) + nc) * DHQK;
    for (uint lr = 0u; lr < TM; ++lr) {{
        float acc_qn = 0.0f;
        device const {T}* q_row = q_base + (pr + lr) * DHQK;
        for (uint d = lane; d < DHQK; d += 32u) {{
            acc_qn += float(q_row[d]) * float(vecN_states[n_off + d]);
        }}
        float qn = simd_sum(acc_qn);
        if (lane == 0u) {{
            tg_n_inter[lr] = qn;
        }}
    }}
    simdgroup_barrier(mem_flags::mem_threadgroup);

{row_regs}
{n_run_init}
{chr(10).join(q_decl)}
{chr(10).join(o_decl)}

{chr(10).join(inter_mac)}

    for (uint j0 = 0u; j0 < pr + TM; j0 += KB) {{
{chr(10).join(st_decl)}
{chr(10).join(s_mac)}
{chr(10).join(gate_scale_lines)}
{chr(10).join(pv_mac)}
    }}

{chr(10).join(finalize_lines)}
    """

    kernel = mx.fast.metal_kernel(
        name=f"mlstm_par_sg_{T}_{C_T}_L{L}_Q{dhqk}_V{dhhv}_{tm}x{kb}x{bn}",
        input_names=[
            "matQ", "matK", "matV", "matC_states", "vecN_states",
            "scaMinter_states", "vecI", "vecB", "scalar_params", "params",
        ],
        output_names=["matHout", "vecNout", "vecMout"],
        header=_SG_HEADER,
        source=src,
    )
    _PAR_CACHE[key] = kernel
    return kernel


def mlstm_chunkwise_parallel_fw_Hintra_simdgroup(
    matQ: mx.array,
    matK: mx.array,
    matV: mx.array,
    matC_states: mx.array,
    vecN_states: mx.array,
    scaMinter_states: mx.array,
    vecI: mx.array,
    vecB: mx.array,
    NC: int,
    L: int,
    qk_scale: float | mx.array,
    eps: float = 1e-6,
    tm: Optional[int] = None,
    kb: Optional[int] = None,
    bn: Optional[int] = None,
) -> Tuple[mx.array, mx.array, mx.array]:
    """Register-resident `simdgroup_matrix` parallel intra+inter chunkwise forward kernel."""
    matQ = mx.contiguous(matQ)
    matK = mx.contiguous(matK)
    matV = mx.contiguous(matV)
    matC_states = mx.contiguous(matC_states)
    vecN_states = mx.contiguous(vecN_states)
    scaMinter_states = mx.contiguous(scaMinter_states)
    vecI = mx.contiguous(vecI)
    vecB = mx.contiguous(vecB)

    B, NH, S, DHQK = matQ.shape
    DHHV = matV.shape[3]
    dtype = matQ.dtype
    c_dtype = matC_states.dtype
    if dtype not in _DTYPE_MAP:
        raise TypeError(f"simdgroup parallel kernel supports float32/float16, got {dtype}")
    if c_dtype not in _DTYPE_MAP:
        raise TypeError(f"simdgroup parallel state dtype supports float32/float16, got {c_dtype}")
    T = _DTYPE_MAP[dtype]
    C_T = _DTYPE_MAP[c_dtype]

    tm_val, kb_val, bn_val = select_sg_parallel_tile(L, DHQK, DHHV, dtype, tm=tm, kb=kb, bn=bn)
    kernel = _get_parallel_kernel(T, C_T, L, DHQK, DHHV, tm_val, kb_val, bn_val)

    params = mx.array([S, NC], dtype=mx.uint32)
    scalar_params = mx.concatenate([
        mx.array(qk_scale, dtype=mx.float32).reshape(1),
        mx.array([float(eps)], dtype=mx.float32),
    ])

    grid = (32 * (DHHV // bn_val), L // tm_val, NC * B * NH)
    threadgroup = (32, 1, 1)

    return kernel(
        inputs=[
            matQ, matK, matV, matC_states, vecN_states,
            scaMinter_states, vecI, vecB, scalar_params, params,
        ],
        output_shapes=[(B, NH, S, DHHV), (B, NH, S), (B, NH, S)],
        output_dtypes=[dtype, mx.float32, mx.float32],
        grid=grid,
        threadgroup=threadgroup,
    )


__all__ = [
    "mlstm_chunkwise_recurrent_fw_C_simdgroup",
    "mlstm_chunkwise_parallel_fw_Hintra_simdgroup",
    "select_sg_recurrent_tile",
    "select_sg_parallel_tile",
]
