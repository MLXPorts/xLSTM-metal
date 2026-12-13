"""mLSTM Parallel Kernel Cell – MLX Implementation (Chunkwise Recurrence)

Overview
--------
The parallel kernel cell is the **"during"** (recurrence) component of
the mLSTM pipeline using a **chunkwise parallel** strategy. It processes
sequences in fixed-size chunks, computing:
  1. **Inter-chunk** recurrence (sequential across chunks)
  2. **Intra-chunk** attention (parallel within each chunk)

This approach balances parallelism (for throughput) with recurrent memory
(for long-range dependencies).

Two-Phase Algorithm
-------------------
Phase 1 (Sequential across chunks):
  For each chunk k = 0..NC-1:
    Compute inter-chunk states (C_k, n_k, m_k) from prior state + chunk content.
  This produces NC + 1 boundary states (including initial state).

Phase 2 (Parallel within chunks):
  For all positions i in all chunks (fully parallel):
    Compute hidden state h_i using:
      - Intra-chunk attention (causal within chunk)
      - Inter-chunk contribution from boundary state C_{k-1}
  Uses Metal-optimized kernel for high throughput.

Why Chunkwise?
--------------
- Full parallel attention over long sequences: O(S²) memory + compute
- Full recurrent: O(S) memory but sequential (slow for long S)
- Chunkwise: O(S · L) intra-chunk + O(S/L) inter-chunk (practical tradeoff)

Chunk Size L
------------
Typical values: 64, 128. Larger L increases intra-chunk parallelism but
requires more memory. Smaller L reduces per-chunk cost but increases
sequential overhead from inter-chunk updates.

State Structure
---------------
State tuple = (C, n, m):
  C : [B, NH, DH_qk, DH_v]  matrix-memory (outer product accumulator)
  n : [B, NH, DH_qk]        normalizer vector
  m : [B, NH]               scalar stabilizer (log-space gating)

Padding
-------
If sequence length S is not divisible by chunk_size L, the inputs are
zero-padded to NC * L (NC = ceil(S / L)). Output is then unpadded back
to length S.

Metal Kernels
-------------
Both recurrent (inter-chunk) and parallel (intra-chunk) phases call
Metal-optimized kernels for efficient execution on Apple Silicon.

Numerical Stability
-------------------
- Input/forget gate preactivations are processed in log-space to avoid
  exponential overflow.
- Query scaling (1 / sqrt(DH_qk)) applied before attention-like operations.
- Mixed precision: compute in `compute_dtype`, store state in `state_dtype`.

Parity
------
Logic mirrors torch-native `mLSTMParallelKernelCell` for cross-backend testing.
"""

from __future__ import annotations
from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from .forward import (
    mlstm_chunkwise_recurrent_fw_C_metal,
    mlstm_chunkwise_parallel_fw_Hintra_metal
)
from .mlstm_recurrent_kernel_cell import mlstm_recurrent_step_loop_metal
from xlstm_metal.mlx_jit.utils.dtype_utils import as_dtype


class mLSTMParallelKernelCell(nn.Module):
    """Chunkwise parallel recurrence kernel for mLSTM (no projections, pure memory).

    Parameters
    ----------
    num_heads : int
        Number of attention heads (NH).
    qk_dim_per_head : int
        Query/key dimension per head.
    v_dim_per_head : int
        Value dimension per head.
    chunk_size : int, default 64
        Chunk length L for parallel processing.
    eps : float, default 1e-6
        Numerical stability epsilon.
    compute_dtype : mx.Dtype, default mx.float32
        Dtype for forward pass activations.
    state_dtype : mx.Dtype, default mx.float32
        Dtype for recurrent state storage (C, n, m).

    Returns (forward)
    -----------------
    h : mx.array [B, NH, S, DH_v]
        Hidden states for all timesteps.
    new_state : (C, n, m)
        Updated boundary state for next call.
    """

    def __init__(
            self,
            num_heads: int,
            qk_dim_per_head: int,
            v_dim_per_head: int,
            chunk_size: int = 64,
            eps: float = 1e-6,
            compute_dtype: mx.Dtype = mx.float32,
            state_dtype: mx.Dtype = mx.float32,
            kernel_backend: str = "auto",
    ):
        super().__init__()

        self.num_heads = num_heads
        self.qk_dim_per_head = qk_dim_per_head
        self.v_dim_per_head = v_dim_per_head
        self.chunk_size = chunk_size
        self.eps = eps
        self.compute_dtype = compute_dtype
        self.state_dtype = state_dtype
        self.kernel_backend = kernel_backend
        qk_dim_value = mx.array(qk_dim_per_head, dtype=self.compute_dtype)
        self.qk_scale = mx.divide(mx.array(1.0, dtype=self.compute_dtype), mx.sqrt(qk_dim_value))

    def __call__(
            self,
            q: mx.array,
            k: mx.array,
            v: mx.array,
            i_preact: mx.array,
            f_preact: mx.array,
            state: Optional[Tuple[mx.array, mx.array, mx.array]] = None
    ) -> Tuple[mx.array, Tuple[mx.array, mx.array, mx.array]]:  # noqa: D401
        """Execute two-phase chunkwise parallel mLSTM recurrence.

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
            Hidden states computed via chunkwise algorithm.
        new_state : (C, n, m)
            Final recurrent state (boundary of last chunk).
        """
        q = as_dtype(q, self.compute_dtype)
        k = as_dtype(k, self.compute_dtype)
        v = as_dtype(v, self.compute_dtype)
        i_preact = as_dtype(i_preact, self.compute_dtype)
        f_preact = as_dtype(f_preact, self.compute_dtype)

        B, NH, S, _ = q.shape
        DHHV = v.shape[3]

        # Extract or initialize state (zero-copy when dtype already matches)
        c_initial = as_dtype(state[0], self.state_dtype) if state and state[0] is not None else None
        n_initial = as_dtype(state[1], self.state_dtype) if state and state[1] is not None else None
        m_initial = as_dtype(state[2], self.state_dtype) if state and state[2] is not None else None

        if S == 0:
            h_empty = mx.zeros((B, NH, 0, DHHV), dtype=self.compute_dtype)
            if c_initial is not None:
                return h_empty, (c_initial, n_initial, m_initial)
            return h_empty, (
                mx.zeros((B, NH, self.qk_dim_per_head, DHHV), dtype=self.state_dtype),
                mx.zeros((B, NH, self.qk_dim_per_head), dtype=self.state_dtype),
                mx.zeros((B, NH), dtype=self.state_dtype),
            )

        # Process exact full chunks via chunkwise Metal kernels and any unaligned
        # remainder S % L via the register-resident recurrent loop so carry state
        # (C, n, m) is NEVER decayed across phantom zero-padded steps.
        L = self.chunk_size
        NC = S // L
        chunk_tokens = NC * L
        tail_tokens = S - chunk_tokens

        h_parts = []
        current_state = (c_initial, n_initial, m_initial) if c_initial is not None else None

        if NC > 0:
            if tail_tokens > 0:
                q_c = q[:, :, :chunk_tokens, :]
                k_c = k[:, :, :chunk_tokens, :]
                v_c = v[:, :, :chunk_tokens, :]
                i_c = i_preact[:, :, :chunk_tokens]
                f_c = f_preact[:, :, :chunk_tokens]
            else:
                q_c, k_c, v_c, i_c, f_c = q, k, v, i_preact, f_preact

            # ===== Phase 1: Recurrent (Inter-chunk states + single-source vecB) =====
            if self.kernel_backend != "legacy":
                matC_states, vecN_states, scaMinter_states, vecB = (
                    mlstm_chunkwise_recurrent_fw_C_metal(
                        matK=k_c,
                        matV=v_c,
                        vecF=f_c,
                        vecI=i_c,
                        matC_initial=c_initial,
                        vecN_initial=n_initial,
                        scaMinter_initial=m_initial,
                        NC=NC,
                        L=L,
                        state_dtype=self.state_dtype,
                        backend=self.kernel_backend,
                        return_vecB=True,
                    )
                )
            else:
                matC_states, vecN_states, scaMinter_states = (
                    mlstm_chunkwise_recurrent_fw_C_metal(
                        matK=k_c,
                        matV=v_c,
                        vecF=f_c,
                        vecI=i_c,
                        matC_initial=c_initial,
                        vecN_initial=n_initial,
                        scaMinter_initial=m_initial,
                        NC=NC,
                        L=L,
                        state_dtype=self.state_dtype,
                        backend=self.kernel_backend,
                    )
                )
                vecF_chunked = as_dtype(f_c, mx.float32).reshape(B, NH, NC, L)
                zero = mx.array(0.0, dtype=mx.float32)
                vecF_logsig = mx.negative(mx.logaddexp(zero, mx.negative(vecF_chunked)))
                vecB = mx.cumsum(vecF_logsig, axis=-1)

            # ===== Phase 2: Parallel (Intra-chunk outputs) =====
            vecI_chunked = i_c.reshape(B, NH, NC, L)

            # Query scaling factor
            qk_scale = as_dtype(self.qk_scale, mx.float32)

            # Parallel kernel (intra-chunk)
            matHout, vecNout, vecMout = mlstm_chunkwise_parallel_fw_Hintra_metal(
                matQ=q_c,
                matK=k_c,
                matV=v_c,
                matC_states=matC_states,
                vecN_states=vecN_states,
                scaMinter_states=scaMinter_states,
                vecI=vecI_chunked,
                vecB=vecB,
                NC=NC,
                L=L,
                qk_scale=qk_scale,
                eps=self.eps,
                backend=self.kernel_backend,
            )

            h_parts.append(as_dtype(matHout, self.compute_dtype))

            # Exact boundary state after the last full chunk (zero phantom padding)
            qk_dim = self.qk_dim_per_head
            current_state = (
                matC_states[:, :, -qk_dim:, :],
                vecN_states[:, :, -qk_dim:],
                scaMinter_states[:, :, -1],
            )

        if tail_tokens > 0:
            if NC > 0:
                q_t = q[:, :, chunk_tokens:, :]
                k_t = k[:, :, chunk_tokens:, :]
                v_t = v[:, :, chunk_tokens:, :]
                i_t = i_preact[:, :, chunk_tokens:]
                f_t = f_preact[:, :, chunk_tokens:]
            else:
                q_t, k_t, v_t, i_t, f_t = q, k, v, i_preact, f_preact

            h_tail, current_state = mlstm_recurrent_step_loop_metal(
                q=q_t,
                k=k_t,
                v=v_t,
                i_preact=i_t,
                f_preact=f_t,
                state=current_state,
                eps=self.eps,
                state_dtype=self.state_dtype,
            )
            h_parts.append(as_dtype(h_tail, self.compute_dtype))

        matHout = h_parts[0] if len(h_parts) == 1 else mx.concatenate(h_parts, axis=2)
        return matHout, current_state


__all__ = ['mLSTMParallelKernelCell']
