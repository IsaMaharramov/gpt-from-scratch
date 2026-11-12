import time
import torch
from torch.nn import functional as F

def generate(
    model,
    prompt_ids: list[int],
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    use_cache: bool = True,
    seed: int | None = None
) -> list[int]:
    
    if seed is not None:
        torch.manual_seed(seed)

    device = next(model.parameters()).device
    idx = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
    
    kv_cache = [None] * model.config.n_layer if use_cache else None

    max_total_len = model.config.block_size
    current_len = idx.size(1)
    if current_len + max_new_tokens > max_total_len:
        raise ValueError(f"Total tokens ({current_len + max_new_tokens}) exceed block_size ({max_total_len})")

    model.eval()
    with torch.no_grad():
        for step in range(max_new_tokens):
            if use_cache and step > 0:
                idx_forward = idx[:, -1:]
            else:
                idx_forward = idx

            if use_cache:
                logits, _, kv_cache = model(idx_forward, kv_cache=kv_cache)
            else:
                logits, _ = model(idx_forward)

            logits = logits[:, -1, :] 

            if temperature == 0.0:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature

                # top-k masking
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("Inf")

                # top-p (nucleus) masking
                if top_p is not None:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

                    sorted_indices_to_remove = cumulative_probs > top_p
                  
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0

                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    logits[indices_to_remove] = -float("Inf")

                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)

            idx = torch.cat((idx, next_id), dim=1)

    return idx[0].tolist()

if __name__ == "__main__":
    from model import GPT, GPTConfig
    import os

    conf = GPTConfig()
    model = GPT(conf)
    
    ckpt_path = "checkpoints/M_best.pt"
    if os.path.exists(ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        print("Loaded checkpoint M_best.pt")
    else:
        print("Checkpoint not found, using untrained model for benchmarking.")

    prompt = [1, 2, 3, 4]
    max_new = 120

    print("Measuring uncached greedy generation speed...")
    t0 = time.time()
    out_uncached = generate(model, prompt, max_new, temperature=0.0, use_cache=False)
    t1 = time.time()
    t_uncached = t1 - t0

    print("Measuring cached greedy generation speed...")
    t0 = time.time()
    out_cached = generate(model, prompt, max_new, temperature=0.0, use_cache=True)
    t1 = time.time()
    t_cached = t1 - t0

    assert out_uncached == out_cached, "Output mismatch between cached and uncached greedy decoding!"
    
    print(f"Outputs match. Uncached time: {t_uncached:.2f}s | Cached time: {t_cached:.2f}s")
    print(f"Speed-up: {t_uncached / t_cached:.2f}x")
    print(f"Cached speed: {max_new / t_cached:.1f} tokens/s")