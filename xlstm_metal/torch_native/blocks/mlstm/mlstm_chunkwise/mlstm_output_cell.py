"""mLSTM Output Cell - handles output processing.

This is the "after" cell in the mLSTM pipeline:
    Input → Projection Cell → Kernel Cell → Output Cell

The output cell transforms kernel outputs back to input space:
- Per-head normalization
- Output gate modulation
- Final linear projection

It contains NO recurrence logic.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from xlstm_metal.torch_native.blocks.mlstm.multihead_norm import MultiHeadLayerNorm


class mLSTMOutputCell(nn.Module):
    """
    mLSTM Output Cell - output transformation only.

    Handles all output processing for mLSTM:
    - Per-head RMS normalization
    - Output gate computation and modulation
    - Final projection back to input space

    No recurrence - just output transformations.

    Args:
        input_size: Input dimension (for x_orig and final output)
        num_heads: Number of attention heads
        v_dim_per_head: Value dimension per head
        use_bias: Whether to use bias in output gate/projection
        eps: Epsilon for RMS normalization
    """

    def __init__(
            self,
            input_size: int,
            num_heads: int,
            v_dim_per_head: int,
            use_bias: bool = False,
            eps: float = 1e-6,
    ):
        super().__init__()

        self.input_size = input_size
        self.num_heads = num_heads
        self.v_dim_per_head = v_dim_per_head
        v_dim = num_heads * v_dim_per_head

        # Multi-head LayerNorm (per-head mean-centered, matching xlstm-jax & HF xLSTMMultiHeadLayerNorm)
        self.norm = MultiHeadLayerNorm(
            num_heads=num_heads,
            head_dim=v_dim_per_head,
            eps=eps,
        )

        # Output gate projection (from original input)
        self.ogate_proj = nn.Linear(input_size, v_dim, bias=use_bias)

        # Final output projection
        self.out_proj = nn.Linear(v_dim, input_size, bias=use_bias)

    def forward(
            self,
            h: torch.Tensor,
            x_orig: torch.Tensor
    ) -> torch.Tensor:
        """
        Process kernel output to final output.

        Args:
            h: Hidden states from kernel [B, NH, S, DH_v]
            x_orig: Original input (for output gate) [B, S, input_size]

        Returns:
            output: Final output [B, S, input_size]
        """
        # Transpose back: [B, NH, S, DH_v] -> [B, S, NH, DH_v]
        h = h.permute(0, 2, 1, 3)

        # Normalize (returns flattened [B, S, NH*DH_v])
        h_norm = self.norm(h)

        # Output gate (from original input, flattened to match h_norm)
        o_gate = torch.sigmoid(self.ogate_proj(x_orig))  # [B, S, NH*DH_v]

        # Gate the normalized hidden states
        h_gated = torch.multiply(h_norm, o_gate)

        # Final output projection
        output = self.out_proj(h_gated)  # [B, S, input_size]

        return output


__all__ = ['mLSTMOutputCell']
