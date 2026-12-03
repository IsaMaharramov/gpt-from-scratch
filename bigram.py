import torch

from train import load_token_ids, save_run_row, vocab_size


def fit(ids: torch.Tensor, size: int) -> torch.Tensor:
    counts = torch.ones(size, size, dtype=torch.float64)
    pairs = ids[:-1] * size + ids[1:]
    counts.view(-1).index_add_(0, pairs, torch.ones(len(pairs), dtype=torch.float64))
    return counts / counts.sum(dim=1, keepdim=True)


def nats_per_token(probs: torch.Tensor, ids: torch.Tensor) -> float:
    return -torch.log(probs[ids[:-1], ids[1:]]).mean().item()


def main() -> None:
    train_ids, val_ids = load_token_ids()
    size = vocab_size()
    probs = fit(train_ids, size)
    train_loss = nats_per_token(probs, train_ids)
    val_loss = nats_per_token(probs, val_ids)
    print(f"bigram train loss {train_loss:.4f} nats/token")
    print(f"bigram validation loss {val_loss:.4f} nats/token")
    save_run_row({
        "run_id": "bigram",
        "params": size * size,
        "best_val_loss": round(val_loss, 4),
        "final_train_loss": round(train_loss, 4),
    })


if __name__ == "__main__":
    main()
