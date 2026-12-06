import torch
import torch.nn as nn
from torch import Tensor

class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        assert d_k % 2 == 0

        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len

        k = torch.arange(0, d_k, 2, device=device, dtype=torch.float32)
        inv_freq = 1.0 / (theta ** (k / d_k))
        positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)

        angles = torch.outer(positions, inv_freq) 
        self.register_buffer("cos_cached", angles.cos(), persistent=False)
        self.register_buffer("sin_cached", angles.sin(), persistent=False)
        


    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: The input tensor of shape (batch_size, seq_len, d_model).
            token_positions: The position indices of the tokens in the sequence.

        Returns:
            A tensor of shape (batch_size, seq_len, d_model) containing the positional embeddings.
        """
        cos = self.cos_cached[token_positions].to(x.dtype)
        sin = self.sin_cached[token_positions].to(x.dtype)

        x_even = x[..., 0::2]
        x_odd  = x[..., 1::2]

        rot_even = x_even * cos - x_odd * sin
        rot_odd  = x_even * sin + x_odd * cos

        out = torch.stack((rot_even, rot_odd), dim=-1)
        return out.flatten(-2) 
       