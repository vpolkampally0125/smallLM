"""Decode (generate text) from a trained Transformer LM.

Features: prompt completion, max new tokens, softmax temperature, top-p (nucleus)
sampling, and stopping at <|endoftext|>.

Library use:
    ids = decode(model, tokenizer.encode(prompt), eot_id=eot_id,
                 max_new_tokens=200, temperature=0.8, top_p=0.9)
    print(tokenizer.decode(ids))

CLI use (match the model flags to the ones you trained with):
    uv run python scratchlm/decode.py --checkpoint ckpt/run.pt \
        --vocab tiny_stories_vocab.pkl --merges tiny_stories_merges.pkl \
        --vocab-size 10000 --context-length 256 --d-model 512 --num-layers 4 \
        --num-heads 16 --d-ff 1344 --prompt "Once upon a time" \
        --max-new-tokens 200 --temperature 0.8 --top-p 0.9
"""
from __future__ import annotations

import argparse
import pickle

import torch

EOT_STRING = "<|endoftext|>"


def sample_next(logits: torch.Tensor, temperature: float = 1.0, top_p: float = 1.0) -> int:
    """Pick one token id from a 1-D tensor of next-token logits."""
    if temperature <= 0:
        return int(torch.argmax(logits).item())

    probs = torch.softmax(logits.float() / temperature, dim=-1)

    if top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_probs, dim=-1)
        drop = (cum - sorted_probs) >= top_p
        sorted_probs = sorted_probs.masked_fill(drop, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum()
        choice = torch.multinomial(sorted_probs, num_samples=1)
        return int(sorted_idx[choice].item())

    return int(torch.multinomial(probs, num_samples=1).item())


@torch.no_grad()
def decode(
    model: torch.nn.Module,
    prompt_ids: list[int],
    max_new_tokens: int = 256,
    temperature: float = 1.0,
    top_p: float = 1.0,
    eot_id: int | None = None,
    context_length: int | None = None,
    device: str | torch.device | None = None,
) -> list[int]:
    """Generate up to max_new_tokens ids after prompt_ids. Stops after emitting eot_id.

    Returns only the newly generated ids (including the final eot_id if it was hit).
    """
    if len(prompt_ids) == 0:
        raise ValueError("prompt_ids must contain at least one token")
    if device is None:
        device = next(model.parameters()).device

    was_training = model.training
    model.eval()

    ids = list(prompt_ids)
    generated: list[int] = []
    for _ in range(max_new_tokens):
        window = ids if context_length is None else ids[-context_length:]
        x = torch.tensor([window], dtype=torch.long, device=device)
        logits = model(x)
        next_id = sample_next(logits[0, -1, :], temperature, top_p)
        ids.append(next_id)
        generated.append(next_id)
        if eot_id is not None and next_id == eot_id:
            break

    if was_training:
        model.train()
    return generated


def generate_text(model, tokenizer, prompt: str, **kwargs) -> str:
    """Convenience wrapper: string in, completion string out."""
    eot = tokenizer.encode(EOT_STRING)
    assert len(eot) == 1, "tokenizer must treat <|endoftext|> as a single special token"
    ids = decode(model, tokenizer.encode(prompt), eot_id=eot[0], **kwargs)
    return tokenizer.decode(ids)


def main() -> None:
    from scratchlm.model import TransformerLM
    from scratchlm.tokenizer import Tokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--vocab", required=True)
    p.add_argument("--merges", required=True)
    p.add_argument("--vocab-size", type=int, required=True)
    p.add_argument("--context-length", type=int, default=256)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--num-heads", type=int, default=16)
    p.add_argument("--d-ff", type=int, default=1344)
    p.add_argument("--rope-theta", type=float, default=10000.0)
    p.add_argument("--prompt", default="Once upon a time")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    with open(args.vocab, "rb") as f:
        vocab = pickle.load(f)
    with open(args.merges, "rb") as f:
        merges = pickle.load(f)
    tokenizer = Tokenizer(vocab, merges, special_tokens=[EOT_STRING])

    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
    ).to(args.device)
    ckpt = torch.load(args.checkpoint, map_location=args.device)
    model.load_state_dict(ckpt["model"])

    text = generate_text(
        model, tokenizer, args.prompt,
        max_new_tokens=args.max_new_tokens, temperature=args.temperature,
        top_p=args.top_p, context_length=args.context_length, device=args.device,
    )
    print(args.prompt + text)


if __name__ == "__main__":
    main()