import torch
from scratchlm.softmax import softmax

def scaled_dot_product_attention(query, key, value, mask=None):
    """
    Computes the scaled dot-product attention.

    Args:
        query: Float[Tensor, "... sequence_length d_k"]: The query tensor.
        key: Float[Tensor, "... sequence_length d_k"]: The key tensor.
        value: Float[Tensor, "... sequence_length d_v"]: The value tensor.
        mask: Optional[Float[Tensor, "... sequence_length sequence_length"]]: An optional mask tensor.

    Returns:
        Float[Tensor, "... sequence_length d_v"]: The output of the attention mechanism.
    """
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / (d_k ** 0.5)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    attention_weights = softmax(scores, dim=-1)
    output = torch.matmul(attention_weights, value)

    return output