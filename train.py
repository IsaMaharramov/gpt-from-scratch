import argparse
import csv
import json
import math
import os
import time
from dataclasses import asdict

import torch

from model import GPT, GPTConfig
from tokenizer import BPETokenizer

DATA_PATH = "data/input.txt"
TOKENIZER_PATH = "tokenizer.json"
TRAIN_IDS_PATH = "data/train_ids.pt"
VAL_IDS_PATH = "data/val_ids.pt"
RUNS_PATH = "runs.csv"
LOG_COLUMNS = ["step", "train_loss", "val_loss", "lr", "tokens_seen"]
RUN_COLUMNS = [
    "run_id", "n_layer", "n_head", "n_embd", "block_size", "max_lr", "max_steps", "ablation",
    "params", "best_val_loss", "final_train_loss", "tokens_per_sec", "wall_time_min",
]
DEFAULTS = {
    "n_layer": 4, "n_head": 4, "n_embd": 128, "block_size": 128, "dropout": 0.1,
    "batch_size": 32, "max_steps": 3000, "max_lr": 1e-3, "warmup_steps": 200,
    "eval_interval": 100, "eval_batches": 50, "grad_clip": 1.0, "seed": 42, "ablation": "none",
}


def split_text(text: str) -> tuple[str, str]:
    cut = int(0.9 * len(text))
    return text[:cut], text[cut:]


def vocab_size() -> int:
    return 256 + len(BPETokenizer.load(TOKENIZER_PATH).merges)


def load_token_ids() -> tuple[torch.Tensor, torch.Tensor]:
    if os.path.exists(TRAIN_IDS_PATH) and os.path.exists(VAL_IDS_PATH):
        return torch.load(TRAIN_IDS_PATH, weights_only=True), torch.load(VAL_IDS_PATH, weights_only=True)
    with open(DATA_PATH, encoding="utf-8") as f:
        train_text, val_text = split_text(f.read())
    tokenizer = BPETokenizer.load(TOKENIZER_PATH)
    train_ids = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
    val_ids = torch.tensor(tokenizer.encode(val_text), dtype=torch.long)
    os.makedirs(os.path.dirname(TRAIN_IDS_PATH), exist_ok=True)
    torch.save(train_ids, TRAIN_IDS_PATH)
    torch.save(val_ids, VAL_IDS_PATH)
    return train_ids, val_ids


def sample_batch(ids, block_size, batch_size, generator, device):
    starts = torch.randint(len(ids) - block_size, (batch_size, 1), generator=generator)
    window = ids[starts + torch.arange(block_size + 1)]
    return window[:, :-1].to(device), window[:, 1:].to(device)


def lr_at(step: int, max_lr: float, warmup_steps: int, max_steps: int) -> float:
    if step < warmup_steps:
        return max_lr * step / warmup_steps
    min_lr = 0.1 * max_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return min_lr + (max_lr - min_lr) * (1 + math.cos(math.pi * progress)) / 2


def build_optimizer(model: GPT, max_lr: float) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for p in model.parameters():
        if p.ndim >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=max_lr, betas=(0.9, 0.95))


def clip_gradients(params: list[torch.Tensor], max_norm: float) -> float:
    grads = [p.grad for p in params if p.grad is not None]
    norm = torch.sqrt(sum((g * g).sum() for g in grads))
    scale = (max_norm / (norm + 1e-6)).clamp(max=1.0)
    for g in grads:
        g.mul_(scale)
    return norm.item()


def estimate_val_loss(model, val_ids, cfg, generator, device) -> float:
    model.eval()
    total = 0.0
    with torch.no_grad():
        for _ in range(cfg["eval_batches"]):
            x, y = sample_batch(val_ids, cfg["block_size"], cfg["batch_size"], generator, device)
            total += model(x, y)[1].item()
    model.train()
    return total / cfg["eval_batches"]


def write_csv(path: str, columns: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def append_csv(path: str, columns: list[str], row: dict) -> None:
    with open(path, "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=columns).writerow(row)


def save_run_row(row: dict) -> None:
    rows = []
    if os.path.exists(RUNS_PATH):
        with open(RUNS_PATH, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["run_id"] != row["run_id"]]
    rows.append(row)
    write_csv(RUNS_PATH, RUN_COLUMNS, rows)


def train(cfg: dict) -> None:
    run_id = cfg["run_id"]
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_ids, val_ids = load_token_ids()

    config = GPTConfig(
        vocab_size=vocab_size(), block_size=cfg["block_size"], n_layer=cfg["n_layer"],
        n_head=cfg["n_head"], n_embd=cfg["n_embd"], dropout=cfg["dropout"], ablation=cfg["ablation"],
    )
    model = GPT(config).to(device)
    params = list(model.parameters())
    optimizer = build_optimizer(model, cfg["max_lr"])
    train_gen = torch.Generator().manual_seed(cfg["seed"])
    val_gen = torch.Generator().manual_seed(cfg["seed"] + 1)
    print(f"run {run_id} on {device}: {model.num_params()} parameters, ablation {cfg['ablation']}", flush=True)

    os.makedirs("logs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    log_path = os.path.join("logs", f"{run_id}.csv")
    write_csv(log_path, LOG_COLUMNS, [])

    tokens_per_step = cfg["batch_size"] * cfg["block_size"]
    best_val_loss = float("inf")
    train_loss = float("nan")
    recent_losses = []
    recent_norms = []
    train_seconds = 0.0
    started = time.time()

    model.train()
    for step in range(1, cfg["max_steps"] + 1):
        step_started = time.time()
        lr = lr_at(step, cfg["max_lr"], cfg["warmup_steps"], cfg["max_steps"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = sample_batch(train_ids, cfg["block_size"], cfg["batch_size"], train_gen, device)
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        recent_norms.append(clip_gradients(params, cfg["grad_clip"]))
        optimizer.step()
        recent_losses.append(loss.item())
        train_seconds += time.time() - step_started

        if step % cfg["eval_interval"] == 0 or step == cfg["max_steps"]:
            train_loss = sum(recent_losses) / len(recent_losses)
            val_loss = estimate_val_loss(model, val_ids, cfg, val_gen, device)
            row = {
                "step": step,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "lr": round(lr, 8),
                "tokens_seen": step * tokens_per_step,
            }
            append_csv(log_path, LOG_COLUMNS, row)
            clipped = sum(n > cfg["grad_clip"] for n in recent_norms)
            print(
                f"{run_id} step {step}/{cfg['max_steps']} train {train_loss:.4f} val {val_loss:.4f} "
                f"lr {lr:.2e} grad_norm max {max(recent_norms):.2f} clipped {clipped}/{len(recent_norms)} "
                f"{time.time() - started:.0f}s",
                flush=True,
            )
            recent_losses, recent_norms = [], []
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    {"model": model.state_dict(), "gpt_config": asdict(config), "run_config": cfg,
                     "step": step, "val_loss": val_loss},
                    os.path.join("checkpoints", f"{run_id}.pt"),
                )

    save_run_row({
        "run_id": run_id,
        "n_layer": cfg["n_layer"],
        "n_head": cfg["n_head"],
        "n_embd": cfg["n_embd"],
        "block_size": cfg["block_size"],
        "max_lr": cfg["max_lr"],
        "max_steps": cfg["max_steps"],
        "ablation": cfg["ablation"],
        "params": model.num_params(),
        "best_val_loss": round(best_val_loss, 4),
        "final_train_loss": round(train_loss, 4),
        "tokens_per_sec": round(cfg["max_steps"] * tokens_per_step / train_seconds),
        "wall_time_min": round((time.time() - started) / 60, 2),
    })
    print(f"run {run_id} done: best val {best_val_loss:.4f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = {**DEFAULTS, **json.load(f)}
    train(cfg)


if __name__ == "__main__":
    main()
