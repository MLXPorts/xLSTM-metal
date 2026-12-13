"""Metal 4 (mpp::tensor_ops) chunkwise forward kernels for mLSTM.

Uses Apple's Metal Performance Primitives (`<MetalPerformancePrimitives/MetalPerformancePrimitives.h>`)
inside `mx.fast.metal_kernel` with cooperative tensors, `matmul2d`, and `reduce_rows`:

1. `mlstm_chunkwise_recurrent_fw_C_mpp`:
   Sequential inter-chunk recurrence across `k = 0..NC-1` with persistent
   cooperative tensor `Cc` and `matmul2d(..., transpose_left=true, multiply_accumulate)`.
2. `mlstm_chunkwise_parallel_fw_Hintra_mpp`:
   Parallel intra-chunk + inter-chunk combine using exact xLSTM exponential
   gates (`D[p, r] = exp(B[p] - B[r] + I[r] - m_combine[p])`, no softmax),
   chaining `Q @ C_k` and `((Q @ K^T) * qk_scale * D) @ V` in one fp32
   cooperative accumulator `Oc` with `reduce_rows(sum)` for the normalizer.
"""

from __future__ import annotations

from typing import Optional, Tuple

import mlx.core as mx

from xlstm_metal.mlx_jit.utils.dtype_utils import as_dtype

_MPP_HEADER = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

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
    mx.float32: ("float", 4),
    mx.float16: ("half", 2),
}

_REC_KERNEL_CACHE: dict[tuple, mx.fast.metal_kernel] = {}
_PAR_KERNEL_CACHE: dict[tuple, mx.fast.metal_kernel] = {}


def _largest_dividing(candidates: tuple[int, ...], dim: int) -> int:
    for c in candidates:
        if c <= dim and dim % c == 0:
            return c
    raise ValueError(f"Dimension {dim} must be a multiple of at least {candidates[-1]} for MPP kernels")


def select_mpp_recurrent_tile(
    L: int,
    dhqk: int,
    dhhv: int,
    in_dtype: mx.Dtype,
    bm: Optional[int] = None,
    bn: Optional[int] = None,
    kl: Optional[int] = None,
    sg: Optional[int] = None,
) -> Tuple[int, int, int, int]:
    """Choose valid (BM, BN, KL, SG) tile parameters dividing (DHQK, DHHV, L)."""
    _, elem_bytes = _DTYPE_MAP[in_dtype]
    bm_val = bm if bm is not None else _largest_dividing((32, 16, 8), dhqk)
    if bn is not None:
        bn_val = bn
    elif dhqk >= 256:
        bn_val = _largest_dividing((64, 32, 16, 8), dhhv)
    else:
        bn_val = _largest_dividing((32, 16, 8), dhhv)
    if dhqk % bm_val or dhhv % bn_val:
        raise ValueError(f"BM={bm_val}, BN={bn_val} must divide DHQK={dhqk}, DHHV={dhhv}")

    if kl is not None:
        kl_val = kl
    else:
        max_kl = max(8, 16384 // (bm_val * elem_bytes))
        cands = tuple(c for c in (32, 16, 8) if c <= max_kl) or (8,)
        kl_val = _largest_dividing(cands, L)
    if L % kl_val:
        raise ValueError(f"KL={kl_val} must divide L={L}")

    if sg is not None:
        sg_val = sg
    elif bm_val >= 32 and bn_val >= 32:
        sg_val = 4
    elif bm_val >= 16 and bn_val >= 16:
        sg_val = 2
    else:
        sg_val = 1
    return bm_val, bn_val, kl_val, sg_val


def select_mpp_parallel_tile(
    L: int,
    dhqk: int,
    dhhv: int,
    dtype: mx.Dtype,
    tm: Optional[int] = None,
    kb: Optional[int] = None,
    bn: Optional[int] = None,
) -> Tuple[int, int, int]:
    """Choose valid (TM, KB, BN) tile parameters dividing (L, L, DHHV)."""
    del dtype
    if tm is not None:
        tm_val = tm
    elif dhqk >= 256:
        tm_val = _largest_dividing((32, 16, 8), L)
    else:
        tm_val = _largest_dividing((16, 8), L)
    kb_val = kb if kb is not None else _largest_dividing((32, 16, 8), L)
    if bn is not None:
        bn_val = bn
    elif dhqk >= 256:
        bn_val = _largest_dividing((64, 32, 16, 8), dhhv)
    else:
        bn_val = _largest_dividing((32, 16, 8), dhhv)
    if L % tm_val or L % kb_val or dhhv % bn_val:
        raise ValueError(f"TM={tm_val}, KB={kb_val}, BN={bn_val} must divide L={L}, DHHV={dhhv}")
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
    kl: int,
    sg: int,
    save_stride: int,
    use_init: int,
    emit_vecb: int = 0,
) -> mx.fast.metal_kernel:
    key = (in_t, state_t, L, dhqk, dhhv, bm, bn, kl, sg, save_stride, use_init, emit_vecb)
    cached = _REC_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    barrier = (
        "simdgroup_barrier(mem_flags::mem_threadgroup);"
        if sg == 1
        else "threadgroup_barrier(mem_flags::mem_threadgroup);"
    )
    if use_init:
        input_names = [
            "matK", "matV", "vecF", "vecI",
            "matC_initial", "vecN_initial", "scaMinter_initial",
            "params",
        ]
        m_init_expr = "float(scaMinter_initial[bh])"
        n_init_expr = "float(vecN_initial[bh * DHQK + row0 + r])"
        c_init_block = f"""
        dev_st_t C_init((device {state_t}*)matC_initial + bh * DHQK * DHHV,
                        dextents<int, 2>(DHHV, DHQK), array<int, 2>{{1, (int)DHHV}});
        auto sCI = C_init.slice<{bn}, {bm}>((int)col0, (int)row0);
        Cc.load(sCI);"""
    else:
        input_names = ["matK", "matV", "vecF", "vecI", "params"]
        m_init_expr = "0.0f"
        n_init_expr = "0.0f"
        c_init_block = f"""
        #pragma clang loop unroll(full)
        for (int i = 0; i < (int)Cc.get_capacity(); ++i) {{
            if (Cc.is_valid_element(i)) Cc[i] = {state_t}(0);
        }}"""

    src = f"""
    const uint S = params[0];
    const uint NC = params[1];
    const uint DHQK = {dhqk}u, DHHV = {dhhv}u, L = {L}u;
    const uint BM = {bm}u, BN = {bn}u, KL = {kl}u, SG = {sg}u;
    const uint SAVE_STRIDE = {save_stride}u;
    const uint num_saved = NC / SAVE_STRIDE + 1u;

    uint tid = thread_position_in_threadgroup.x;
    uint nthreads = 32u * SG;
    uint idx_bn = threadgroup_position_in_grid.x;
    uint idx_bm = threadgroup_position_in_grid.y;
    uint bh = threadgroup_position_in_grid.z;
    uint row0 = idx_bm * BM;
    uint col0 = idx_bn * BN;

    typedef tensor<device {in_t}, dextents<int, 2>, tensor_inline> dev_in_t;
    typedef tensor<device {state_t}, dextents<int, 2>, tensor_inline> dev_st_t;
    typedef tensor<threadgroup {in_t}, dextents<int, 2>, tensor_inline> tg_in_t;

    threadgroup float tg_flog[{L}];
    threadgroup float tg_abar[{L}];
    threadgroup float tg_meta[2];
    threadgroup float tg_n[{bm}];
    threadgroup float tg_m_curr[1];
    threadgroup {in_t} tg_K[{kl} * {bm}];

    if (tid == 0u) {{
        tg_m_curr[0] = {m_init_expr};
    }}
    if (idx_bn == 0u) {{
        for (uint r = tid; r < BM; r += nthreads) {{
            tg_n[r] = {n_init_expr};
        }}
    }}

    dev_st_t C_out((device {state_t}*)matC_states + bh * num_saved * DHQK * DHHV,
                   dextents<int, 2>(DHHV, num_saved * DHQK), array<int, 2>{{1, (int)DHHV}});
    dev_in_t V_all((device {in_t}*)matV + bh * S * DHHV,
                   dextents<int, 2>(DHHV, S), array<int, 2>{{1, (int)DHHV}});
    tg_in_t K_tg(tg_K, dextents<int, 2>(BM, KL), array<int, 2>{{1, (int)BM}});

    constexpr auto dC = matmul2d_descriptor({bm}, {bn}, {kl}, true, false, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dC, execution_simdgroups<{sg}>> opC;
    auto sK0 = K_tg.slice<{bm}, {kl}>(0, 0);
    auto sV0 = V_all.slice<{bn}, {kl}>((int)col0, 0);
    auto Cc = opC.get_destination_cooperative_tensor<remove_addrspace_t<decltype(sK0)>, remove_addrspace_t<decltype(sV0)>, {state_t}>();
    {c_init_block}
    {barrier}

    for (uint k = 0u; k < NC; ++k) {{
        if (k % SAVE_STRIDE == 0u) {{
            uint idx_save = k / SAVE_STRIDE;
            auto sCO = C_out.slice<{bn}, {bm}>((int)col0, (int)(idx_save * DHQK + row0));
            Cc.store(sCO);
            if (idx_bn == 0u) {{
                for (uint r = tid; r < BM; r += nthreads) {{
                    vecN_states[bh * num_saved * DHQK + idx_save * DHQK + row0 + r] = {state_t}(tg_n[r]);
                }}
            }}
            if (idx_bm == 0u && idx_bn == 0u && tid == 0u) {{
                scaMinter_states[bh * num_saved + idx_save] = {state_t}(tg_m_curr[0]);
            }}
        }}

        // Pinned Phase 1 reduction tree (matches simdgroup backend bit-for-bit):
        // simdgroup 0 (tid < 32) computes tg_flog once, forward prefix vecB_out,
        // and exact reverse suffix tail_sum with simdgroup_barrier inside SG 0.
        if (tid < 32u) {{
            uint lane = tid;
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
            if (lane == 0u) {{
                float m_curr = tg_m_curr[0];
                float m_next = fmax(total_flog + m_curr, amax);
                tg_meta[0] = exp(total_flog + m_curr - m_next);
                tg_meta[1] = m_next;
            }}
        }}
        {barrier}

        float m_next = tg_meta[1];
        for (uint i = tid; i < L; i += nthreads) {{
            tg_abar[i] = exp(tg_abar[i] - m_next);
        }}
        {barrier}

        float gbar = tg_meta[0];
        #pragma clang loop unroll(full)
        for (int i = 0; i < (int)Cc.get_capacity(); ++i) {{
            if (Cc.is_valid_element(i)) Cc[i] = {state_t}(float(Cc[i]) * gbar);
        }}
        if (idx_bn == 0u) {{
            for (uint r = tid; r < BM; r += nthreads) {{
                tg_n[r] *= gbar;
            }}
        }}

        for (uint t0 = 0u; t0 < L; t0 += KL) {{
            uint k_base = bh * S * DHQK + (k * L + t0) * DHQK + row0;
            for (uint idx = tid; idx < KL * BM; idx += nthreads) {{
                uint t = idx / BM;
                uint r = idx % BM;
                tg_K[idx] = {in_t}(float(matK[k_base + t * DHQK + r]) * tg_abar[t0 + t]);
            }}
            {barrier}

            if (idx_bn == 0u) {{
                for (uint r = tid; r < BM; r += nthreads) {{
                    float acc_n = 0.0f;
                    for (uint t = 0u; t < KL; ++t) {{
                        acc_n += float(tg_K[t * BM + r]);
                    }}
                    tg_n[r] += acc_n;
                }}
            }}

            auto sV = V_all.slice<{bn}, {kl}>((int)col0, (int)(k * L + t0));
            opC.run(sK0, sV, Cc);
            {barrier}
        }}

        if (tid == 0u) {{
            tg_m_curr[0] = m_next;
        }}
        {barrier}
    }}

    if (NC % SAVE_STRIDE == 0u) {{
        uint idx_save = NC / SAVE_STRIDE;
        auto sCO = C_out.slice<{bn}, {bm}>((int)col0, (int)(idx_save * DHQK + row0));
        Cc.store(sCO);
        if (idx_bn == 0u) {{
            for (uint r = tid; r < BM; r += nthreads) {{
                vecN_states[bh * num_saved * DHQK + idx_save * DHQK + row0 + r] = {state_t}(tg_n[r]);
            }}
        }}
        if (idx_bm == 0u && idx_bn == 0u && tid == 0u) {{
            scaMinter_states[bh * num_saved + idx_save] = {state_t}(tg_m_curr[0]);
        }}
    }}
    """

    output_names = (
        ["matC_states", "vecN_states", "scaMinter_states", "vecB_out"]
        if emit_vecb
        else ["matC_states", "vecN_states", "scaMinter_states"]
    )
    kernel = mx.fast.metal_kernel(
        name=f"mlstm_rec_mpp_{in_t}_{state_t}_L{L}_Q{dhqk}_V{dhhv}_{bm}x{bn}x{kl}_sg{sg}_s{save_stride}_i{use_init}_b{emit_vecb}",
        input_names=input_names,
        output_names=output_names,
        header=_MPP_HEADER,
        source=src,
    )
    _REC_KERNEL_CACHE[key] = kernel
    return kernel


def mlstm_chunkwise_recurrent_fw_C_mpp(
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
    kl: Optional[int] = None,
    sg: Optional[int] = None,
    return_vecB: bool = False,
) -> Tuple[mx.array, ...]:
    """Metal 4 (mpp::tensor_ops) recurrent inter-chunk forward kernel."""
    matK = mx.contiguous(matK)
    matV = mx.contiguous(matV)
    vecF = mx.contiguous(vecF)
    vecI = mx.contiguous(vecI)

    B, NH, S, DHQK = matK.shape
    DHHV = matV.shape[3]
    in_dtype = matK.dtype
    if in_dtype not in _DTYPE_MAP:
        raise TypeError(f"MPP recurrent kernel supports float32/float16, got {in_dtype}")
    st_dtype = state_dtype or in_dtype
    if st_dtype not in _DTYPE_MAP:
        raise TypeError(f"MPP recurrent state_dtype supports float32/float16, got {st_dtype}")

    in_t, _ = _DTYPE_MAP[in_dtype]
    state_t, _ = _DTYPE_MAP[st_dtype]
    bm_val, bn_val, kl_val, sg_val = select_mpp_recurrent_tile(L, DHQK, DHHV, in_dtype, bm=bm, bn=bn, kl=kl, sg=sg)

    use_init = 1 if matC_initial is not None else 0
    emit_vecb = 1 if return_vecB else 0
    kernel = _get_recurrent_kernel(
        in_t, state_t, L, DHQK, DHHV, bm_val, bn_val, kl_val, sg_val,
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
    grid = (32 * sg_val * (DHHV // bn_val), DHQK // bm_val, B * NH)
    threadgroup = (32 * sg_val, 1, 1)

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
    cached = _PAR_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    if T == "float":
        s_t = "float"
        p_decl = f"    auto P_ct = opO.get_left_input_cooperative_tensor<float, float, float, int>();\n    auto Oc = opO.get_destination_cooperative_tensor<remove_addrspace_t<decltype(P_ct)>, v_t, float>();"
        p_tg_decl = ""
        p_handoff = f"""
        P_ct = opO.get_left_input_cooperative_tensor<float, float, float, int>(S_ct);
        opO.run(P_ct, sV, Oc);"""
        store_o_block = "Oc.store(sO);"
    else:
        # Keep scores S_ct and row reduction rsum in float32 to prevent catastrophic
        # half-precision cancellation in n_denom, staging P through 2 KB threadgroup half.
        s_t = "float"
        p_tg_decl = f"""
    threadgroup {T} tg_p[{tm} * {kb}];
    typedef tensor<threadgroup {T}, dextents<int, 2>, tensor_inline> tg_p_t;
    tg_p_t P_tg(tg_p, dextents<int, 2>({kb}, {tm}), array<int, 2>{{1, (int){kb}}});
    auto sP = P_tg.slice<{kb}, {tm}>(0, 0);"""
        p_decl = "    auto Oc = opO.get_destination_cooperative_tensor<remove_addrspace_t<decltype(sP)>, v_t, float>();"
        p_handoff = f"""
        #pragma clang loop unroll(full)
        for (int i = 0; i < (int)S_ct.get_capacity(); ++i) {{
            if (S_ct.is_valid_element(i)) {{
                auto idx = S_ct.get_multidimensional_index(i);
                tg_p[idx[1] * (int)KB + idx[0]] = {T}(S_ct[i]);
            }}
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
        opO.run(sP, sV, Oc);
        simdgroup_barrier(mem_flags::mem_threadgroup);"""
        store_o_block = f"""
    #pragma clang loop unroll(full)
    for (int i = 0; i < (int)Oc.get_capacity(); ++i) {{
        if (Oc.is_valid_element(i)) {{
            auto idx = Oc.get_multidimensional_index(i);
            matHout[(bh * S + nc * L + pr + (uint)idx[1]) * DHHV + col0 + (uint)idx[0]] = {T}(Oc[i]);
        }}
    }}"""

    if T == C_T:
        inter_block = """
    // Inter-chunk: Oc = diag(bbar_scaled) @ (Q @ C_k)
    opInter.run(sQ, sC, Oc);
    #pragma clang loop unroll(full)
    for (int i = 0; i < (int)Oc.get_capacity(); ++i) {
        if (Oc.is_valid_element(i)) {
            Oc[i] *= tg_bbar[Oc.get_multidimensional_index(i)[1]];
        }
    }"""
    else:
        # Native Metal 4 mixed-dtype matmul2d (e.g. half Q x float C_k -> float):
        # run opInter into its own cooperative layout and hand off via threadgroup
        # float tile into Oc so C_k is never cast to half in DRAM or truncated.
        inter_block = f"""
    {{
        typedef remove_addrspace_t<decltype(sC)> c_t;
        auto Oc_inter = opInter.get_destination_cooperative_tensor<q_t, c_t, float>();
        opInter.run(sQ, sC, Oc_inter);
        #pragma clang loop unroll(full)
        for (int i = 0; i < (int)Oc_inter.get_capacity(); ++i) {{
            if (Oc_inter.is_valid_element(i)) {{
                Oc_inter[i] *= tg_bbar[Oc_inter.get_multidimensional_index(i)[1]];
            }}
        }}
        threadgroup float tg_inter[{tm} * {bn}];
        typedef tensor<threadgroup float, dextents<int, 2>, tensor_inline> tg_inter_t;
        tg_inter_t Inter_tg(tg_inter, dextents<int, 2>({bn}, {tm}), array<int, 2>{{1, (int){bn}}});
        auto sInter = Inter_tg.slice<{bn}, {tm}>(0, 0);
        Oc_inter.store(sInter);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        Oc.load(sInter);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }}"""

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

    threadgroup float tg_vgate[{L}];
    threadgroup float tg_u[{tm}];
    threadgroup float tg_bbar[{tm}];
    threadgroup float tg_mcomb[{tm}];
    threadgroup float tg_n[{tm}];
    threadgroup float tg_inv[{tm}];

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

    typedef tensor<device {T}, dextents<int, 2>, tensor_inline> dev_t;
    typedef tensor<device {C_T}, dextents<int, 2>, tensor_inline> dev_c_t;
    dev_t Q_chunk((device {T}*)matQ + (bh * S + nc * L) * DHQK,
                  dextents<int, 2>(DHQK, L), array<int, 2>{{1, (int)DHQK}});
    dev_t K_chunk((device {T}*)matK + (bh * S + nc * L) * DHQK,
                  dextents<int, 2>(DHQK, L), array<int, 2>{{1, (int)DHQK}});
    dev_t V_chunk((device {T}*)matV + (bh * S + nc * L) * DHHV,
                  dextents<int, 2>(DHHV, L), array<int, 2>{{1, (int)DHHV}});
    dev_c_t C_k((device {C_T}*)matC_states + (bh * (NC + 1u) + nc) * DHQK * DHHV,
                dextents<int, 2>(DHHV, DHQK), array<int, 2>{{1, (int)DHHV}});
    dev_t O_chunk(matHout + (bh * S + nc * L) * DHHV,
                  dextents<int, 2>(DHHV, L), array<int, 2>{{1, (int)DHHV}});

    auto sQ = Q_chunk.slice<{dhqk}, {tm}>(0, (int)pr);
    auto sK0 = K_chunk.slice<{dhqk}, {kb}>(0, 0);
    auto sV0 = V_chunk.slice<{bn}, {kb}>((int)col0, 0);
    auto sC = C_k.slice<{bn}, {dhqk}>((int)col0, 0);
    auto sO = O_chunk.slice<{bn}, {tm}>((int)col0, (int)pr);
    {p_tg_decl}

    typedef remove_addrspace_t<decltype(sQ)> q_t;
    typedef remove_addrspace_t<decltype(sK0)> k_t;
    typedef remove_addrspace_t<decltype(sV0)> v_t;

    constexpr auto dInter = matmul2d_descriptor({tm}, {bn}, {dhqk}, false, false, false,
                                                matmul2d_descriptor::mode::multiply);
    constexpr auto dS = matmul2d_descriptor({tm}, {kb}, {dhqk}, false, true);
    constexpr auto dO = matmul2d_descriptor({tm}, {bn}, {kb}, false, false, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dInter, execution_simdgroups<1>> opInter;
    matmul2d<dS, execution_simdgroups<1>> opS;
    matmul2d<dO, execution_simdgroups<1>> opO;

    auto S_ct = opS.get_destination_cooperative_tensor<q_t, k_t, {s_t}>();
{p_decl}
    auto rsum = opS.get_row_reduction_destination_cooperative_tensor<q_t, k_t, {s_t}>();
{inter_block}

    // Inter-chunk normalizer: tg_n[lr] = (Q[lr] . n_k) * bbar_scaled[lr]
    uint n_off = (bh * (NC + 1u) + nc) * DHQK;
    for (uint lr = 0u; lr < TM; ++lr) {{
        float acc_qn = 0.0f;
        uint q_off = (bh * S + nc * L + pr + lr) * DHQK;
        for (uint d = lane; d < DHQK; d += 32u) {{
            acc_qn += float(matQ[q_off + d]) * float(vecN_states[n_off + d]);
        }}
        float qn = simd_sum(acc_qn);
        if (lane == 0u) {{
            tg_n[lr] = qn * tg_bbar[lr];
        }}
    }}
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Intra-chunk causal blocks
    for (int j0 = 0; j0 < (int)(pr + TM); j0 += (int)KB) {{
        auto sK = K_chunk.slice<{dhqk}, {kb}>(0, j0);
        auto sV = V_chunk.slice<{bn}, {kb}>((int)col0, j0);
        opS.run(sQ, sK, S_ct);

        #pragma clang loop unroll(full)
        for (int i = 0; i < (int)S_ct.get_capacity(); ++i) {{
            if (S_ct.is_valid_element(i)) {{
                auto idx = S_ct.get_multidimensional_index(i);
                int c_col = j0 + idx[0];
                int r_row = (int)pr + idx[1];
                if (c_col <= r_row) {{
                    float d_val = exp(tg_u[idx[1]] + tg_vgate[c_col]);
                    S_ct[i] = float(S_ct[i]) * qk_scale * d_val;
                }} else {{
                    S_ct[i] = 0.0f;
                }}
            }}
        }}

        reduce_rows(S_ct, rsum, reduction_operation::sum, reduction_operation_identity<{s_t}>::sum_identity);
        #pragma clang loop unroll(full)
        for (int i = 0; i < (int)rsum.get_capacity(); ++i) {{
            if (rsum.is_valid_element(i)) {{
                tg_n[rsum.get_multidimensional_index(i)[0]] += float(rsum[i]);
            }}
        }}
        {p_handoff}
    }}

    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint lr = lane; lr < TM; lr += 32u) {{
        float nd = fmax(fabs(tg_n[lr]), exp(-tg_mcomb[lr]));
        tg_inv[lr] = 1.0f / (nd + eps);
        if (idx_bn == 0u) {{
            uint out_idx = bh * S + nc * L + pr + lr;
            vecNout[out_idx] = nd;
            vecMout[out_idx] = tg_mcomb[lr];
        }}
    }}
    simdgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (int i = 0; i < (int)Oc.get_capacity(); ++i) {{
        if (Oc.is_valid_element(i)) {{
            Oc[i] *= tg_inv[Oc.get_multidimensional_index(i)[1]];
        }}
    }}
    {store_o_block}
    """

    kernel = mx.fast.metal_kernel(
        name=f"mlstm_par_mpp_{T}_{C_T}_L{L}_Q{dhqk}_V{dhhv}_{tm}x{kb}x{bn}",
        input_names=[
            "matQ", "matK", "matV", "matC_states", "vecN_states",
            "scaMinter_states", "vecI", "vecB", "scalar_params", "params",
        ],
        output_names=["matHout", "vecNout", "vecMout"],
        header=_MPP_HEADER,
        source=src,
    )
    _PAR_KERNEL_CACHE[key] = kernel
    return kernel


def mlstm_chunkwise_parallel_fw_Hintra_mpp(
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
    """Metal 4 (mpp::tensor_ops) parallel intra+inter chunkwise forward kernel."""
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
        raise TypeError(f"MPP parallel kernel supports float32/float16, got {dtype}")
    if c_dtype not in _DTYPE_MAP:
        raise TypeError(f"MPP parallel state dtype supports float32/float16, got {c_dtype}")
    T, _ = _DTYPE_MAP[dtype]
    C_T, _ = _DTYPE_MAP[c_dtype]

    tm_val, kb_val, bn_val = select_mpp_parallel_tile(L, DHQK, DHHV, dtype, tm=tm, kb=kb, bn=bn)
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
    "mlstm_chunkwise_recurrent_fw_C_mpp",
    "mlstm_chunkwise_parallel_fw_Hintra_mpp",
    "select_mpp_recurrent_tile",
    "select_mpp_parallel_tile",
]
