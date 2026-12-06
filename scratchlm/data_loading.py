import numpy as np
import numpy.typing as npt
import torch


def get_batch(
    dataset: npt.NDArray,
    batch_size: int,
    context_length: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a batch of (input, target) sequences from a 1-D array of token IDs.

    Returns two LongTensors of shape (batch_size, context_length) on `device`.
    targets[i] is inputs[i] shifted one token to the right.
    """
    starts = np.random.randint(0, len(dataset) - context_length, size=batch_size)

    inputs = np.stack([dataset[s : s + context_length] for s in starts])
    targets = np.stack([dataset[s + 1 : s + context_length + 1] for s in starts])

    inputs = torch.from_numpy(inputs.astype(np.int64)).to(device)
    targets = torch.from_numpy(targets.astype(np.int64)).to(device)
    return inputs, targets