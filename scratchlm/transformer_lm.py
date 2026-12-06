
from torch import nn
import torch
from scratchlm.transformer_block import transformer_block
from scratchlm.embedding import Embedding
from scratchlm.rmsnorm import RMSNorm
from scratchlm.linear import Linear


class transformer_lm(nn.Module):
    def __init__(self, vocab_size: int, context_length: int, d_model: int, num_layers: int, num_heads: int, d_ff: int, rope_theta: float, device=None, dtype=None):        
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.num_layers = num_layers

        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            block = transformer_block(d_model=d_model,num_heads=num_heads,d_ff=d_ff,max_seq_len=context_length,theta=rope_theta,device=device,dtype=dtype)
            self.layers.append(block)

        self.ln_final = RMSNorm(d_model, eps=1e-5, device=device, dtype=dtype)

        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        x = self.token_embeddings(x)
        for layer in self.layers:
            x = layer(x, token_positions)
        x = self.ln_final(x)
        logits = self.lm_head(x)
        return logits


