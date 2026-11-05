import os
import torch
import pandas as pd
from tokenizer import BPETokenizer


def main():
    with open("data/input.txt", "r", encoding="utf-8") as f:
        full_text = f.read()

    split_idx = int(0.9 * len(full_text))
    train_text = full_text[:split_idx]
    val_text = full_text[split_idx:]

    # Encode to token IDs
    print("Loading tokenizer and encoding texts...")
    tok = BPETokenizer.load("tokenizer.json")
    train_ids = torch.tensor(tok.encode(train_text), dtype=torch.long)
    val_ids = torch.tensor(tok.encode(val_text), dtype=torch.long)

    vocab_size = 1024

    # Build bigram count matrix with add-one smoothing
    print("Building bigram count matrix...")
    counts = torch.ones((vocab_size, vocab_size), dtype=torch.float64)

    # Fast counting using scatter_add
    idx1 = train_ids[:-1]
    idx2 = train_ids[1:]
    linear_idx = idx1 * vocab_size + idx2
    counts.view(-1).scatter_add_(0, linear_idx, torch.ones_like(linear_idx, dtype=torch.float64))

    probs = counts / counts.sum(dim=1, keepdim=True)

    print("Evaluating on validation set...")
    val_idx1 = val_ids[:-1]
    val_idx2 = val_ids[1:]
    
    val_probs = probs[val_idx1, val_idx2]
    val_loss = -torch.log(val_probs).mean().item()
    
    print(f"Bigram baseline validation loss: {val_loss:.4f} nats per token")

    # Log to runs.csv
    csv_file = "runs.csv"
    columns = [
        "run_id", "n_layer", "n_head", "n_embd", "block_size", 
        "max_lr", "max_steps", "ablation", "params", 
        "best_val_loss", "final_train_loss", "tokens_per_sec", "wall_time_min"
    ]
    
    new_row = {col: "" for col in columns}
    new_row["run_id"] = "bigram"
    new_row["best_val_loss"] = round(val_loss, 4)
    
    if not os.path.exists(csv_file):
        df = pd.DataFrame([new_row])
        df.to_csv(csv_file, index=False, columns=columns)
    else:
        df = pd.read_csv(csv_file)
        # Overwrite bigram run if it already exists from a previous script execution
        df = df[df["run_id"] != "bigram"]
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_csv(csv_file, index=False, columns=columns)
        
    print(f"Logged to {csv_file}")


if __name__ == "__main__": #https://gemini.google.com/app/cf4db35b34a8f1f7
    main()