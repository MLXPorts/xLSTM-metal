#!/usr/bin/env python3
"""Head-to-head competition benchmark: Metal 4 (mpp::tensor_ops) vs register-resident simdgroup_matrix vs MLX-native vs Legacy.

Benchmarks:
1. Chunkwise mLSTM prefill (Phase 1 recurrent_fw_C, Phase 2 parallel_fw_Hintra, end-to-end)
   across TiRex-like, medium, and xLSTM-7B shapes in float32 and float16.
2. Decode & short-sequence recurrence (S=1, 16, 63): fused GPU register loop vs MLX Python loop.
3. RMSNorm (simd_sum, no host sync) and full mLSTMBlock prefill/decode throughput.

Usage:
    PYTHONPATH=. python3 bench/bench_mlstm_kernels.py
    PYTHONPATH=. python3 bench/bench_mlstm_kernels.py --sweep
    PYTHONPATH=. python3 bench/bench_mlstm_kernels.py --quick
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Callable

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from xlstm_metal.mlx_jit.blocks.mlstm.mlstm_block import mLSTMBlock
from xlstm_metal.mlx_jit.blocks.mlstm.mlstm_chunkwise.forward.mlstm_chunkwise_mpp import (
    mlstm_chunkwise_parallel_fw_Hintra_mpp,
    mlstm_chunkwise_recurrent_fw_C_mpp,
)
from xlstm_metal.mlx_jit.blocks.mlstm.mlstm_chunkwise.forward.mlstm_chunkwise_parallel_fw_Hintra import (
    mlstm_chunkwise_parallel_fw_Hintra_metal,
)
from xlstm_metal.mlx_jit.blocks.mlstm.mlstm_chunkwise.forward.mlstm_chunkwise_recurrent_fw_C import (
    mlstm_chunkwise_recurrent_fw_C_metal,
)
from xlstm_metal.mlx_jit.blocks.mlstm.mlstm_chunkwise.forward.mlstm_chunkwise_simdgroup import (
    mlstm_chunkwise_parallel_fw_Hintra_simdgroup,
    mlstm_chunkwise_recurrent_fw_C_simdgroup,
)
from xlstm_metal.mlx_jit.blocks.mlstm.mlstm_chunkwise.mlstm_recurrent_kernel_cell import (
    mLSTMRecurrentKernelCell,
)
from xlstm_metal.mlx_jit.blocks.rms_norm import RMSNormCell


def med_ms(fn: Callable[[], object], warmup: int = 2, iters: int = 7) -> float:
    """Measure median GPU execution time in milliseconds."""
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    mx.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        mx.eval(out)
        mx.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return sorted(ts)[len(ts) // 2]


def mlstm_chunkwise_mlx_ref(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    i_preact: mx.array,
    f_preact: mx.array,
    chunk_size: int = 64,
    eps: float = 1e-6,
):
    """Clean pure-MLX chunkwise mLSTM reference for throughput & accuracy comparison."""
    B, NH, S, DHQK = q.shape
    DHHV = v.shape[-1]
    NC = S // chunk_size
    L = chunk_size
    in_dt = q.dtype

    qc = q.astype(mx.float32).reshape(B, NH, NC, L, DHQK)
    kc = k.astype(mx.float32).reshape(B, NH, NC, L, DHQK)
    vc = v.astype(mx.float32).reshape(B, NH, NC, L, DHHV)
    ic = i_preact.astype(mx.float32).reshape(B, NH, NC, L)
    fc = f_preact.astype(mx.float32).reshape(B, NH, NC, L)

    f_log = -mx.logaddexp(mx.array(0.0, dtype=mx.float32), -fc)
    vecB = mx.cumsum(f_log, axis=-1)
    scaG = vecB[:, :, :, -1]
    vecA = scaG[:, :, :, None] - vecB + ic

    C = mx.zeros((B, NH, DHQK, DHHV), dtype=mx.float32)
    n = mx.zeros((B, NH, DHQK), dtype=mx.float32)
    m = mx.zeros((B, NH), dtype=mx.float32)

    Cs, ns, ms = [C], [n], [m]
    for c_idx in range(NC):
        a_k = vecA[:, :, c_idx, :]
        g_k = scaG[:, :, c_idx]
        m_next = mx.maximum(g_k + m, mx.max(a_k, axis=-1))
        gbar = mx.exp(g_k + m - m_next)
        abar = mx.exp(a_k - m_next[:, :, None])
        k_scaled = kc[:, :, c_idx, :, :] * abar[:, :, :, None]
        C = gbar[:, :, None, None] * C + mx.matmul(k_scaled.transpose(0, 1, 3, 2), vc[:, :, c_idx, :, :])
        n = gbar[:, :, None] * n + mx.sum(k_scaled, axis=2)
        m = m_next
        Cs.append(C)
        ns.append(n)
        ms.append(m)

    C_all = mx.stack(Cs[:-1], axis=2)
    n_all = mx.stack(ns[:-1], axis=2)
    m_all = mx.stack(ms[:-1], axis=2)

    ltr = mx.tril(mx.ones((L, L), dtype=mx.bool_))
    logD = vecB[:, :, :, :, None] - vecB[:, :, :, None, :] + ic[:, :, :, None, :]
    logD = mx.where(ltr[None, None, None, :, :], logD, mx.array(-float("inf"), dtype=mx.float32))
    m_intra = mx.max(logD, axis=-1)
    m_inter = vecB + m_all[:, :, :, None]
    m_comb = mx.maximum(m_inter, m_intra)

    D = mx.exp(logD - m_comb[:, :, :, :, None])
    qk_scale = DHQK ** -0.5
    S_mat = mx.matmul(qc, kc.transpose(0, 1, 2, 4, 3)) * qk_scale
    M_mat = S_mat * D
    bbar = mx.exp(m_inter - m_comb)
    q_gated = qc * (bbar[:, :, :, :, None] * qk_scale)

    h_num = mx.matmul(q_gated, C_all) + mx.matmul(M_mat, vc)
    n_raw = mx.matmul(q_gated, n_all[:, :, :, :, None]).squeeze(-1) + mx.sum(M_mat, axis=-1)
    n_den = mx.maximum(mx.abs(n_raw), mx.exp(-m_comb)) + eps
    h_out = (h_num / n_den[:, :, :, :, None]).reshape(B, NH, S, DHHV).astype(in_dt)
    return h_out, C, n, m


def _legacy_rmsnorm_kernel():
    src = """
    uint tg_size = params[2];
    uint global_tid = thread_position_in_grid.x;
    uint row = global_tid / tg_size;
    uint tid = thread_position_in_threadgroup.x;
    uint rows = params[0];
    uint cols = params[1];
    if (row >= rows) return;
    uint base_idx = row * cols;
    threadgroup float partial_sums[256];
    float local_sum = 0.0f;
    for (uint idx = tid; idx < cols; idx += tg_size) {
        float val = float(inp[base_idx + idx]);
        local_sum += val * val;
    }
    partial_sums[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint i = 0; i < tg_size; ++i) total += partial_sums[i];
        partial_sums[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms_inv = rsqrt(partial_sums[0] / float(cols) + eps_param[0]);
    for (uint idx = tid; idx < cols; idx += tg_size) {
        out[base_idx + idx] = float(inp[base_idx + idx]) * rms_inv * float(weight[idx]);
    }
    """
    return mx.fast.metal_kernel(
        name="legacy_rmsnorm_bench",
        input_names=["inp", "weight", "eps_param", "params"],
        output_names=["out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=src,
    )


def run_chunkwise_bench(quick: bool, sweep: bool) -> None:
    print("\n" + "=" * 96)
    print("1. CHUNKWISE PREFILL COMPETITION: Metal 4 (mpp::tensor_ops) vs simdgroup_matrix vs MLX vs Legacy")
    print("=" * 96)

    shapes = (
        [(1, 4, 512, 64, 128, 64), (1, 8, 512, 256, 512, 64)]
        if quick
        else [
            (1, 4, 512, 64, 128, 64),
            (1, 8, 1024, 128, 256, 64),
            (1, 8, 512, 256, 512, 64),
            (1, 8, 2048, 256, 512, 64),
        ]
    )
    iters = 3 if quick else 7

    for dt in (mx.float32, mx.float16):
        dt_name = "fp32" if dt == mx.float32 else "fp16"
        for B, NH, S, DHQK, DHHV, L in shapes:
            NC = S // L
            mx.random.seed(0)
            q = mx.random.normal((B, NH, S, DHQK)).astype(dt)
            k = mx.random.normal((B, NH, S, DHQK)).astype(dt)
            v = mx.random.normal((B, NH, S, DHHV)).astype(dt)
            i_p = mx.clip(mx.random.normal((B, NH, S)) * 2.0, -15.0, 15.0).astype(dt)
            f_p = mx.clip(mx.random.normal((B, NH, S)) * 2.0, -15.0, 15.0).astype(dt)
            mx.eval(q, k, v, i_p, f_p)

            h_ref, c_ref, _, _ = mlstm_chunkwise_mlx_ref(q, k, v, i_p, f_p, chunk_size=L)
            mx.eval(h_ref, c_ref)
            ref_ms = med_ms(lambda: mlstm_chunkwise_mlx_ref(q, k, v, i_p, f_p, chunk_size=L)[0], iters=iters)

            vecI_c = i_p.reshape(B, NH, NC, L)
            vecB = mx.cumsum(-mx.logaddexp(mx.array(0.0), -f_p.astype(mx.float32).reshape(B, NH, NC, L)), axis=-1)
            qk_scale = DHQK ** -0.5
            mx.eval(vecI_c, vecB)

            print(f"\n[{dt_name}] B={B} NH={NH} S={S} DHQK={DHQK} DHHV={DHHV} L={L} (NC={NC}) | MLX-native: {ref_ms:7.3f} ms")

            def bench_pair(label: str, p1_fn, p2_fn):
                cs, ns, ms_s = p1_fn()
                mx.eval(cs, ns, ms_s)
                h_out, _, _ = p2_fn(cs, ns, ms_s)
                mx.eval(h_out)
                t_p1 = med_ms(p1_fn, iters=iters)
                t_p2 = med_ms(lambda: p2_fn(cs, ns, ms_s)[0], iters=iters)
                t_tot = med_ms(lambda: p2_fn(*p1_fn())[0], iters=iters)
                diff = float(mx.max(mx.abs(h_out.astype(mx.float32) - h_ref.astype(mx.float32))))
                rel = diff / (float(mx.max(mx.abs(h_ref.astype(mx.float32)))) + 1e-8)
                print(
                    f"  {label:<34}  P1={t_p1:6.3f} ms  P2={t_p2:6.3f} ms  Total={t_tot:6.3f} ms "
                    f"({ref_ms / t_tot:5.2f}x vs MLX)  maxdiff={diff:.2e} (rel {rel:.2e})"
                )
                return t_p1, t_p2, t_tot

            bench_pair(
                "Auto (phase-tuned hybrid)",
                lambda: mlstm_chunkwise_recurrent_fw_C_metal(k, v, f_p, i_p, None, None, None, NC, L, state_dtype=mx.float32, backend="auto"),
                lambda cs, ns, ms_s: mlstm_chunkwise_parallel_fw_Hintra_metal(q, k, v, cs, ns, ms_s, vecI_c, vecB, NC, L, qk_scale, backend="auto"),
            )
            bench_pair(
                "MPP (default)",
                lambda: mlstm_chunkwise_recurrent_fw_C_mpp(k, v, f_p, i_p, None, None, None, NC, L, state_dtype=mx.float32),
                lambda cs, ns, ms_s: mlstm_chunkwise_parallel_fw_Hintra_mpp(q, k, v, cs, ns, ms_s, vecI_c, vecB, NC, L, qk_scale),
            )
            bench_pair(
                "simdgroup (default)",
                lambda: mlstm_chunkwise_recurrent_fw_C_simdgroup(k, v, f_p, i_p, None, None, None, NC, L, state_dtype=mx.float32),
                lambda cs, ns, ms_s: mlstm_chunkwise_parallel_fw_Hintra_simdgroup(q, k, v, cs, ns, ms_s, vecI_c, vecB, NC, L, qk_scale),
            )
            if dt == mx.float32 and DHQK <= 128 and S <= 1024:
                bench_pair(
                    "Legacy scalar (fixed)",
                    lambda: mlstm_chunkwise_recurrent_fw_C_metal(k, v, f_p, i_p, None, None, None, NC, L, backend="legacy"),
                    lambda cs, ns, ms_s: mlstm_chunkwise_parallel_fw_Hintra_metal(q, k, v, cs, ns, ms_s, vecI_c, vecB, NC, L, qk_scale, backend="legacy"),
                )

            if sweep:
                print("  -- Phase 1 sweep --")
                for bm, bn, kl, sg in ((32, 32, 32, 2), (32, 32, 32, 4), (32, 64, 32, 4), (64, 32, 32, 4), (64, 64, 32, 4), (64, 64, 64, 4)):
                    if DHQK % bm or DHHV % bn or L % kl:
                        continue
                    try:
                        t1 = med_ms(lambda bm=bm, bn=bn, kl=kl, sg=sg: mlstm_chunkwise_recurrent_fw_C_mpp(
                            k, v, f_p, i_p, None, None, None, NC, L, state_dtype=mx.float32, bm=bm, bn=bn, kl=kl, sg=sg
                        ), iters=iters)
                        print(f"    MPP P1 {bm}x{bn}x{kl} sg{sg}: {t1:6.3f} ms")
                    except Exception as e:
                        print(f"    MPP P1 {bm}x{bn}x{kl} sg{sg}: ERR {str(e).splitlines()[0][:100]}")
                for bm, bn in ((16, 16), (16, 32), (16, 64), (32, 32)):
                    if DHQK % bm or DHHV % bn:
                        continue
                    try:
                        t1 = med_ms(lambda bm=bm, bn=bn: mlstm_chunkwise_recurrent_fw_C_simdgroup(
                            k, v, f_p, i_p, None, None, None, NC, L, state_dtype=mx.float32, bm=bm, bn=bn
                        ), iters=iters)
                        print(f"    SG  P1 {bm}x{bn}:         {t1:6.3f} ms")
                    except Exception as e:
                        print(f"    SG  P1 {bm}x{bn}:         ERR {str(e).splitlines()[0][:100]}")

                cs_ref, ns_ref, ms_ref = mlstm_chunkwise_recurrent_fw_C_mpp(k, v, f_p, i_p, None, None, None, NC, L, state_dtype=mx.float32)
                mx.eval(cs_ref, ns_ref, ms_ref)
                print("  -- Phase 2 sweep --")
                for tm, kb, bn in ((16, 32, 32), (16, 64, 32), (32, 32, 32), (32, 64, 32), (32, 32, 64)):
                    if L % tm or L % kb or DHHV % bn or (tm % kb and kb % tm):
                        continue
                    try:
                        t2 = med_ms(lambda tm=tm, kb=kb, bn=bn: mlstm_chunkwise_parallel_fw_Hintra_mpp(
                            q, k, v, cs_ref, ns_ref, ms_ref, vecI_c, vecB, NC, L, qk_scale, tm=tm, kb=kb, bn=bn
                        )[0], iters=iters)
                        print(f"    MPP P2 tm={tm} kb={kb} bn={bn}: {t2:6.3f} ms")
                    except Exception as e:
                        print(f"    MPP P2 tm={tm} kb={kb} bn={bn}: ERR {str(e).splitlines()[0][:100]}")
                for tm, kb, bn in ((8, 32, 32), (8, 32, 16), (16, 32, 16), (16, 32, 32), (16, 16, 32)):
                    if L % tm or L % kb or DHHV % bn or (tm % kb and kb % tm):
                        continue
                    try:
                        t2 = med_ms(lambda tm=tm, kb=kb, bn=bn: mlstm_chunkwise_parallel_fw_Hintra_simdgroup(
                            q, k, v, cs_ref, ns_ref, ms_ref, vecI_c, vecB, NC, L, qk_scale, tm=tm, kb=kb, bn=bn
                        )[0], iters=iters)
                        print(f"    SG  P2 tm={tm} kb={kb} bn={bn}: {t2:6.3f} ms")
                    except Exception as e:
                        print(f"    SG  P2 tm={tm} kb={kb} bn={bn}: ERR {str(e).splitlines()[0][:100]}")


def run_recurrent_decode_bench(quick: bool) -> None:
    print("\n" + "=" * 96)
    print("2. DECODE & SHORT-SEQUENCE RECURRENCE (xLSTM-7B dims: B=1, NH=8, DHQK=256, DHHV=512)")
    print("=" * 96)
    B, NH, DHQK, DHHV = 1, 8, 256, 512
    iters = 5 if quick else 11
    for dt in (mx.float32, mx.float16):
        dt_name = "fp32" if dt == mx.float32 else "fp16"
        rec_metal = mLSTMRecurrentKernelCell(NH, DHQK, DHHV, compute_dtype=dt, state_dtype=mx.float32, backend="metal")
        rec_mlx = mLSTMRecurrentKernelCell(NH, DHQK, DHHV, compute_dtype=dt, state_dtype=mx.float32, backend="mlx")
        c0 = mx.zeros((B, NH, DHQK, DHHV), dtype=mx.float32)
        n0 = mx.zeros((B, NH, DHQK), dtype=mx.float32)
        m0 = mx.zeros((B, NH), dtype=mx.float32)
        mx.eval(c0, n0, m0)
        for S in (1, 16, 63):
            mx.random.seed(3)
            q = mx.random.normal((B, NH, S, DHQK)).astype(dt)
            k = mx.random.normal((B, NH, S, DHQK)).astype(dt)
            v = mx.random.normal((B, NH, S, DHHV)).astype(dt)
            i_p = mx.random.normal((B, NH, S)).astype(dt)
            f_p = mx.random.normal((B, NH, S)).astype(dt)
            mx.eval(q, k, v, i_p, f_p)
            t_metal = med_ms(lambda: rec_metal(q, k, v, i_p, f_p, (c0, n0, m0))[0], iters=iters)
            t_mlx = med_ms(lambda: rec_mlx(q, k, v, i_p, f_p, (c0, n0, m0))[0], iters=iters)
            print(f"  [{dt_name}] S={S:2d} | Fused Metal loop: {t_metal:6.3f} ms | Unfused MLX loop: {t_mlx:7.3f} ms | Speedup: {t_mlx / t_metal:6.2f}x")


def run_rmsnorm_and_block_bench(quick: bool) -> None:
    print("\n" + "=" * 96)
    print("3. RMSNORM (simd_sum + no .item() sync) & FULL mLSTMBlock (D=4096, NH=8)")
    print("=" * 96)
    iters = 5 if quick else 11
    leg_k = _legacy_rmsnorm_kernel()
    for rows, cols in ((1, 4096), (512, 4096)):
        x = mx.random.normal((rows, cols))
        w = mx.ones((cols,))
        eps = mx.array([1e-6], dtype=mx.float32)
        tg_leg = min(256, cols)
        params_leg = mx.array([rows, cols, tg_leg], dtype=mx.uint32)
        mx.eval(x, w, eps, params_leg)
        norm = RMSNormCell(dims=cols, eps=1e-6)
        t_new = med_ms(lambda: norm(x), iters=iters)

        def run_leg():
            (out,) = leg_k(inputs=[x, w, eps, params_leg], output_shapes=[x.shape], output_dtypes=[mx.float32],
                           grid=(rows * tg_leg, 1, 1), threadgroup=(tg_leg, 1, 1))
            _ = mx.any(mx.isnan(out)).item()
            return out

        t_old = med_ms(run_leg, iters=iters)
        print(f"  RMSNorm [{rows:3d}, {cols}] | simd_sum (no sync): {t_new:6.3f} ms | legacy (tid==0 + NaN .item()): {t_old:6.3f} ms | {t_old / t_new:5.2f}x")

    block = mLSTMBlock(block_index=0, embedding_dim=4096, num_heads=8, chunk_size=64, compute_dtype=mx.float32, state_dtype=mx.float32)
    mx.eval(block.parameters())
    x_pre = mx.random.normal((1, 512, 4096))
    x_dec = mx.random.normal((1, 1, 4096))
    mx.eval(x_pre, x_dec)
    _, st = block(x_pre)
    mx.eval(st)

    for bk in ("mpp", "simdgroup", "legacy"):
        if bk == "legacy":
            # Legacy is known slow/inapplicable at Q=256 only for comparison if needed; skip Q=256 legacy
            continue
        block.mlstm_cell.parallel_kernel.kernel_backend = bk
        t_pre = med_ms(lambda: block(x_pre)[0], iters=iters)
        print(f"  mLSTMBlock Prefill S=512 (parallel={bk:<9}): {t_pre:7.3f} ms")

    block.mlstm_cell.recurrent_kernel.backend = "metal"
    t_dec_m = med_ms(lambda: block(x_dec, st)[0], iters=iters)
    block.mlstm_cell.recurrent_kernel.backend = "mlx"
    t_dec_x = med_ms(lambda: block(x_dec, st)[0], iters=iters)
    print(f"  mLSTMBlock Decode  S=1   (recurrent=metal):    {t_dec_m:7.3f} ms | (recurrent=mlx): {t_dec_x:7.3f} ms | {t_dec_x / t_dec_m:5.2f}x")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Metal 4 MPP vs simdgroup_matrix vs MLX mLSTM kernels")
    parser.add_argument("--sweep", action="store_true", help="Run tile/simdgroup tuning sweeps")
    parser.add_argument("--quick", action="store_true", help="Run a fast subset of shapes")
    args = parser.parse_args()

    print(f"Device: {mx.default_device()}, MLX: {mx.__version__}")
    run_chunkwise_bench(quick=args.quick, sweep=args.sweep)
    run_recurrent_decode_bench(quick=args.quick)
    run_rmsnorm_and_block_bench(quick=args.quick)


if __name__ == "__main__":
    main()
