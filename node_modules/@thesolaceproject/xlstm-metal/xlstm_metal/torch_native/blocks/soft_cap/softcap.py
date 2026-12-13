"""PyTorch soft-cap module with optional Metal kernel acceleration."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .softcap_metal import soft_cap as metal_soft_cap



class SoftCapCell(nn.Module):
    """NCPS-style cell that applies the soft-cap non-linearity."""

    def __init__(self, cap_value: Optional[float] = None) -> None:
        super().__init__()
        self.register_buffer(
            "_cap",
            torch.tensor(float(cap_value) if cap_value is not None else 0.0),
            persistent=False,
        )

    def forward(self, x: torch.Tensor, cap_value: Optional[float] = None) -> torch.Tensor:
        cap = float(cap_value) if cap_value is not None else float(self._cap.item())
        if cap <= 0.0:
            return x
        if x.device.type != "mps":
            raise RuntimeError("SoftCapCell requires tensors on MPS for Metal execution")
        orig_dtype = x.dtype
        x_in = x.to(torch.float32) if orig_dtype != torch.float32 else x
        out = metal_soft_cap(x_in, cap)
        if out.dtype != orig_dtype:
            out = out.to(orig_dtype)
        return out


soft_cap = SoftCapCell()

__all__ = ["SoftCapCell", "soft_cap"]
