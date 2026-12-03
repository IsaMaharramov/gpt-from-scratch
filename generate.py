import argparse
import time

import torch
from torch.nn import functional as F

from model import GPT, GPTConfig, KVCache


def keep_top_k(logits: torch.Tensor, k: int) -> torch.Tensor:
    values, indices = torch.topk(logits, min(k, logits.shape[-1]), dim=-1)
    kept = torch.full_like(logits, float("-inf"))
    return kept.scatter(-1, indices, values)


def keep_top_p(logits: torch.Tensor, p: float) -> torch.Tensor:
    sorted_probs, order = torch.sort(F.softmax(logits, dim=-1), dim=-1, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    mass_before = torch.cat([torch.zeros_like(cumulative[..., :1]), cumulative[..., :-1]], dim=-1)
    keep_sorted = mass_before < p
    keep_sorted[..., 0] = True
    keep = torch.zeros_like(keep_sorted).scatter(-1, order, keep_sorted)
    return logits.masked_fill(~keep, float("-inf"))


def choose_next(logits, temperature, top_k, top_p, generator) -> int:
    if temperature == 0:
        return int(torch.argmax(logits, dim=-1))
    logits = logits / temperature
    if top_k is not None:
        logits = keep_top_k(logits, top_k)
    if top_p is not None:
        logits = keep_top_p(logits, top_p)
    probs = F.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, 1, generator=generator))


def generate(model, prompt_ids: list[int], max_new_tokens: int, temperature: float = 1.0,
             top_k: int | None = None, top_p: float | None = None,
             use_cache: bool = True, seed: int | None = None) -> list[int]:
    if len(prompt_ids) == 0:
        raise ValueError("prompt_ids must contain at least one token")
    if len(prompt_ids) + max_new_tokens > model.config.block_size:
        raise ValueError(f"prompt plus new tokens exceed block_size {model.config.block_size}")

    device = next(model.parameters()).device
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
    cache = KVCache(model.config.n_layer) if use_cache else None
    ids = list(prompt_ids)
    pending = list(ids)

    was_training = model.training
    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            x = torch.tensor([pending], dtype=torch.long, device=device)
            logits, _ = model(x, cache=cache)
            next_id = choose_next(logits[0, -1], temperature, top_k, top_p, generator)
            ids.append(next_id)
            pending = [next_id] if use_cache else list(ids)
    model.train(was_training)
    return ids


def load_run(run_id: str, device: str = "cpu") -> GPT:
    checkpoint = torch.load(f"checkpoints/{run_id}.pt", map_location=device, weights_only=True)
    model = GPT(GPTConfig(**checkpoint["gpt_config"]))
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


def benchmark(model: GPT, prompt_ids: list[int], new_tokens: int, repeats: int) -> None:
    speed = {}
    outputs = {}
    for use_cache in (False, True):
        generate(model, prompt_ids, 8, temperature=0, use_cache=use_cache)
        started = time.perf_counter()
        for _ in range(repeats):
            outputs[use_cache] = generate(model, prompt_ids, new_tokens, temperature=0, use_cache=use_cache)
        speed[use_cache] = new_tokens * repeats / (time.perf_counter() - started)
    print(f"greedy outputs identical: {outputs[False] == outputs[True]}")
    print(f"without cache: {speed[False]:.1f} tokens/s")
    print(f"with cache:    {speed[True]:.1f} tokens/s")
    print(f"speed-up:      {speed[True] / speed[False]:.2f}x")


def main() -> None:
    from tokenizer import BPETokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="M")
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--samples", type=int, default=0)
    parser.add_argument("--out", default="samples.txt")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    tokenizer = BPETokenizer.load("tokenizer.json")
    model = load_run(args.run)
    prompt_ids = tokenizer.encode(args.prompt)
    print(f"run {args.run}, {model.num_params()} parameters, prompt {args.prompt!r} = {prompt_ids}")

    if args.benchmark:
        benchmark(model, prompt_ids, args.new_tokens, args.repeats)

    if args.samples > 0:
        with open(args.out, "w", encoding="utf-8") as f:
            for seed in range(1, args.samples + 1):
                ids = generate(model, prompt_ids, args.new_tokens, temperature=args.temperature,
                               top_k=args.top_k, top_p=args.top_p, seed=seed)
                f.write(f"=== sample {seed} | run {args.run} | temperature {args.temperature} | "
                        f"seed {seed} | {args.new_tokens} new tokens ===\n")
                f.write(tokenizer.decode(ids) + "\n\n")
        print(f"wrote {args.samples} samples to {args.out}")


if __name__ == "__main__":
    main()
