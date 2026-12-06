import torch
import torch.nn as nn
from scratchlm.linear import Linear
from scratchlm.scaled_dot_product import scaled_dot_product_attention
from scratchlm.rope import RotaryPositionalEmbedding  


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        max_seq_len: int | None = None,
        theta: float | None = None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_v = d_model // num_heads

        self.q_proj = Linear(d_model, num_heads * self.d_k, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, num_heads * self.d_k, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, num_heads * self.d_v, device=device, dtype=dtype)
        self.output_proj = Linear(num_heads * self.d_v, d_model, device=device, dtype=dtype)

        if theta is not None and max_seq_len is not None:
            self.rope = RotaryPositionalEmbedding(theta, self.d_k, max_seq_len, device=device)
        else:
            self.rope = None

    def _split_heads(self, t: torch.Tensor, head_dim: int) -> torch.Tensor:
        leading_shape = t.shape[:-1]
        t = t.reshape(*leading_shape, self.num_heads, head_dim)
        return t.transpose(-3, -2)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        seq_len = x.shape[-2]

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = self._split_heads(q, self.d_k)
        k = self._split_heads(k, self.d_k)
        v = self._split_heads(v, self.d_v)

        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(seq_len, device=x.device)
            head_positions = token_positions.unsqueeze(-2)
            q = self.rope(q, head_positions)
            k = self.rope(k, head_positions)

        causal_mask = torch.tril(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device)
        )

        attn_output = scaled_dot_product_attention(q, k, v, causal_mask)
        attn_output = attn_output.transpose(-3, -2)
        attn_output = attn_output.reshape(*x.shape[:-1], self.num_heads * self.d_v)

        return self.output_proj(attn_output)