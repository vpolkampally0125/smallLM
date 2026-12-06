import torch
from torch import Tensor


def cross_entropy(logits: Tensor, targets: Tensor) -> Tensor:
    """
    logits:  (..., vocab_size)  float — o_i for every position in the batch
    targets: (...)              int   — x_{i+1}, the true next-token IDs
    returns: scalar — mean of −log softmax(o_i)[x_{i+1}] over all batch dims
    """
    shifted = logits - logits.max(dim=-1, keepdim=True).values          

    log_sum_exp = torch.log(torch.exp(shifted).sum(dim=-1))             

    target_logit = shifted.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  

    return (log_sum_exp - target_logit).mean()