import os
import time
import math
import json
import argparse
import numpy as np
import pandas as pd
import torch

from tokenizer import BPETokenizer
from model import GPTConfig, GPT


def get_cached_tokens(data_path: str = "data/input.txt", tok_path: str = "tokenizer.json"):
    train_cache = "data/train_ids.pt"
    val_cache = "data/val_ids.pt"

    if os.path.exists(train_cache) and os.path.exists(val_cache):
        train_ids = torch.load(train_cache, weights_only=True)
        val_ids = torch.load(val_cache, weights_only=True)
        return train_ids, val_ids

    print("Caching tokenized train and validation splits to disk...")
    with open(data_path, "r", encoding="utf-8") as f:
        full_text = f.read()

    split_idx = int(0.9 * len(full_text))
    train_text = full_text[:split_idx]
    val_text = full_text[split_idx:]

    tok = BPETokenizer.load(tok_path)
    train_ids = torch.tensor(tok.encode(train_text), dtype=torch.long)
    val_ids = torch.tensor(tok.encode(val_text), dtype=torch.long)

    os.makedirs("data", exist_ok=True)
    torch.save(train_ids, train_cache)
    torch.save(val_ids, val_cache)
    return train_ids, val_ids


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, generator: torch.Generator, device: torch.device):
    ix = torch.randint(0, len(data) - block_size, (batch_size,), generator=generator)
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
    return x.to(device), y.to(device)


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float) -> float:
    min_lr = 0.1 * max_lr
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / max(1, (max_steps - warmup_steps))
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def estimate_val_loss(
    model: GPT, val_ids: torch.Tensor, block_size: int, batch_size: int, seed: int, device: torch.device, eval_batches: int = 50
) -> float:
    model.eval()
    val_gen = torch.Generator()
    val_gen.manual_seed(seed + 10000)
    losses = torch.zeros(eval_batches)
    for k in range(eval_batches):
        X, Y = get_batch(val_ids, block_size, batch_size, val_gen, device)
        _, loss = model(X, Y)
        losses[k] = loss.item()
    model.train()
    return losses.mean().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to JSON config file")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    run_id = cfg["run_id"]
    n_layer = cfg["n_layer"]
    n_head = cfg["n_head"]
    n_embd = cfg["n_embd"]
    block_size = cfg["block_size"]
    dropout = cfg.get("dropout", 0.1)
    batch_size = cfg.get("batch_size", 32)
    max_steps = cfg["max_steps"]
    max_lr = cfg["max_lr"]
    warmup_steps = cfg.get("warmup_steps", 200)
    eval_interval = cfg.get("eval_interval", 100)
    seed = cfg.get("seed", 42)
    ablation = cfg.get("ablation", "none")

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Starting run '{run_id}' on device: {device} | ablation: {ablation}")

    train_ids, val_ids = get_cached_tokens()

    gpt_conf = GPTConfig(
        vocab_size=1024,
        block_size=block_size,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        dropout=dropout,
        ablation=ablation,
    )
    model = GPT(gpt_conf).to(device)
    num_params = model.num_params()
    print(f"Model parameters: {num_params:,}")

    # AdamW with weight decay 0.1 ONLY on parameters with >= 2 dimensions
    unique_params = list(dict.fromkeys(model.parameters()))
    decay_params = [p for p in unique_params if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for p in unique_params if p.requires_grad and p.dim() < 2]
    optim_groups = [
        {"params": decay_params, "weight_decay": 0.1},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(optim_groups, lr=max_lr, betas=(0.9, 0.95))

    os.makedirs("logs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    log_path = os.path.join("logs", f"{run_id}.csv")

    train_gen = torch.Generator()
    train_gen.manual_seed(seed)

    log_rows = []
    best_val_loss = float("inf")
    final_train_loss = float("nan")
    tokens_seen = 0
    t0 = time.time()

    model.train()
    for step in range(1, max_steps + 1):
        lr = get_lr(step - 1, warmup_steps, max_steps, max_lr)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        X, Y = get_batch(train_ids, block_size, batch_size, train_gen, device)
        _, loss = model(X, Y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        tokens_seen += batch_size * block_size
        final_train_loss = loss.item()

        if step % eval_interval == 0 or step == max_steps:
            val_loss = estimate_val_loss(model, val_ids, block_size, batch_size, seed + step, device)
            elapsed = time.time() - t0
            print(
                f"Step {step:4d}/{max_steps} | train_loss: {final_train_loss:.4f} | "
                f"val_loss: {val_loss:.4f} | lr: {lr:.6f} | tokens: {tokens_seen} | time: {elapsed:.1f}s"
            )

            log_rows.append(
                {
                    "step": step,
                    "train_loss": round(final_train_loss, 4),
                    "val_loss": round(val_loss, 4),
                    "lr": round(lr, 6),
                    "tokens_seen": tokens_seen,
                }
            )
            pd.DataFrame(log_rows).to_csv(
                log_path, index=False, columns=["step", "train_loss", "val_loss", "lr", "tokens_seen"]
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                ckpt_path = os.path.join("checkpoints", f"{run_id}_best.pt")
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": cfg,
                        "step": step,
                        "best_val_loss": best_val_loss,
                    },
                    ckpt_path,
                )

    total_time_sec = time.time() - t0
    wall_time_min = total_time_sec / 60.0
    tokens_per_sec = tokens_seen / max(total_time_sec, 1e-6)

    runs_csv = "runs.csv"
    columns = [
        "run_id", "n_layer", "n_head", "n_embd", "block_size",
        "max_lr", "max_steps", "ablation", "params",
        "best_val_loss", "final_train_loss", "tokens_per_sec", "wall_time_min"
    ]
    run_row = {
        "run_id": run_id,
        "n_layer": n_layer,
        "n_head": n_head,
        "n_embd": n_embd,
        "block_size": block_size,
        "max_lr": max_lr,
        "max_steps": max_steps,
        "ablation": ablation,
        "params": num_params,
        "best_val_loss": round(best_val_loss, 4),
        "final_train_loss": round(final_train_loss, 4),
        "tokens_per_sec": round(tokens_per_sec, 1),
        "wall_time_min": round(wall_time_min, 2),
    }

    if not os.path.exists(runs_csv):
        df = pd.DataFrame([run_row])
        df.to_csv(runs_csv, index=False, columns=columns)
    else:
        df = pd.read_csv(runs_csv)
        df = df[df["run_id"] != run_id]
        df = pd.concat([df, pd.DataFrame([run_row])], ignore_index=True)
        df.to_csv(runs_csv, index=False, columns=columns)

    print(f"Finished run '{run_id}'. Best val_loss: {best_val_loss:.4f} | Logged to {runs_csv} and {log_path}")


if __name__ == "__main__":
    main()