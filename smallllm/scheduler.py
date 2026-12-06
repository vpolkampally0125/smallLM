import math


def get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:
    """Cosine annealing learning rate schedule with linear warm-up.

    it: current iteration t
    max_learning_rate: alpha_max
    min_learning_rate: alpha_min
    warmup_iters: T_w
    cosine_cycle_iters: T_c (final iteration of cosine annealing)
    """
    if it < warmup_iters:
        return (it / warmup_iters) * max_learning_rate

    if it <= cosine_cycle_iters:
        progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return min_learning_rate + cosine * (max_learning_rate - min_learning_rate)

    return min_learning_rate