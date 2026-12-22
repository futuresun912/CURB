"""Message quantisation (bits per message).

Per-message symmetric uniform quantisation: each transmitted vector is sent as
``bits`` bits per coordinate plus one float32 scale (its max-abs), and decoded as
``round(x / s * L) / L * s`` with ``L = 2^(bits-1) - 1``. One bit sends the sign
and the mean magnitude. The receiver sees only the decoded vector; nothing the
receiver computes locally (the virtual coordinates) is quantised.
"""
from __future__ import annotations

import torch

HEADER_BITS = 32


def quantize(x: torch.Tensor, bits: int | None) -> torch.Tensor:
    if bits is None or bits >= 32:
        return x
    if bits == 1:
        return torch.sign(x) * x.abs().mean(dim=-1, keepdim=True)
    s = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    L = 2 ** (int(bits) - 1) - 1
    return torch.round(x / s * L) / L * s


def bits_per_message(dims, bits: int | None) -> int:
    """Payload of one message made of vectors of the given widths."""
    if bits is None or bits >= 32:
        return int(sum(dims)) * 32
    return int(sum(dims)) * int(bits) + HEADER_BITS * len(dims)
