# models/positional_encoding.py
import torch
import math


def sinusoidal_encoding(coords, dim):
    """
    coords: [B, L, 3]
    dim: embedding dim, must be divisible by 6
    return: [B, L, dim]
    """
    assert dim % 6 == 0, "Embedding dim must be divisible by 6"

    device = coords.device
    B, L, _ = coords.shape

    num_freq = dim // 6

    pe = torch.zeros(B, L, dim, device=device)

    div_term = torch.exp(
        torch.arange(num_freq, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / num_freq)
    )  # [num_freq]

    for i in range(3):
        pe[..., i * 2 * num_freq : i * 2 * num_freq + num_freq] = \
            torch.sin(coords[..., i:i+1] * div_term)

        pe[..., i * 2 * num_freq + num_freq : (i + 1) * 2 * num_freq] = \
            torch.cos(coords[..., i:i+1] * div_term)

    return pe
