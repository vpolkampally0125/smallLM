from collections.abc import Iterable

import torch


def gradient_clipping(
    parameters: Iterable[torch.nn.Parameter],
    max_l2_norm: float,
    eps: float = 1e-6,
) -> None:
    """Clip the combined gradient of all parameters to at most max_l2_norm (in place).

    The l2 norm is computed over all gradients together, as if they were
    concatenated into one vector. If that norm exceeds max_l2_norm, every
    gradient is scaled by max_l2_norm / (norm + eps). Parameters whose
    grad is None are skipped.
    """
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return

    with torch.no_grad():
        total_norm = torch.sqrt(sum(g.pow(2).sum() for g in grads))
        if total_norm > max_l2_norm:
            scale = max_l2_norm / (total_norm + eps)
            for g in grads:
                g.mul_(scale)