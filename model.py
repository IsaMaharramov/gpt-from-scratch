import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 1024
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1
    ablation: str = "none"


class KVCache:
    def __init__(self, n_layer: int):
        self.keys = [None] * n_layer
        self.values = [None] * n_layer

    def length(self) -> int:
        if self.keys[0] is None:
            return 0
        return self.keys[0].shape[2]

    def extend(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        if self.keys[layer] is not None:
            k = torch.cat([self.keys[layer], k], dim=2)
            v = torch.cat([self.values[layer], v], dim=2)
        self.keys[layer] = k
        self.values[layer] = v
        return k, v


class Attention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        if config.n_embd % config.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.out = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.drop = nn.Dropout(config.dropout)

    def to_heads(self, t: torch.Tensor) -> torch.Tensor:
        batch, length, _ = t.shape
        return t.reshape(batch, length, self.n_head, self.head_dim).permute(0, 2, 1, 3)

    def forward(self, x: torch.Tensor, cache: KVCache | None = None, layer: int = 0) -> torch.Tensor:
        batch, length, width = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = self.to_heads(q), self.to_heads(k), self.to_heads(v)
        if cache is not None:
            k, v = cache.extend(layer, k, v)
        total = k.shape[2]
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        visible = torch.ones(length, total, dtype=torch.bool, device=x.device).tril(diagonal=total - length)
        scores = scores.masked_fill(~visible, float("-inf"))
        weights = self.drop(F.softmax(scores, dim=-1))
        merged = (weights @ v).permute(0, 2, 1, 3).reshape(batch, length, width)
        return self.out(merged)


class FeedForward(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.up = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.down = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.down(F.gelu(self.up(x), approximate="tanh")))


class DecoderBlock(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.post_ln = config.ablation == "post_ln"
        self.norm1 = nn.LayerNorm(config.n_embd)
        self.attn = Attention(config)
        self.norm2 = nn.LayerNorm(config.n_embd)
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor, cache: KVCache | None = None, layer: int = 0) -> torch.Tensor:
        if self.post_ln:
            x = self.norm1(x + self.attn(x, cache, layer))
            return self.norm2(x + self.ffn(x))
        x = x + self.attn(self.norm1(x), cache, layer)
        return x + self.ffn(self.norm2(x))


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        if config.ablation == "no_pos_emb":
            self.position_embedding = None
        else:
            self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.embedding_dropout = nn.Dropout(config.dropout)
        for i in range(config.n_layer):
            self.add_module(f"block{i}", DecoderBlock(config))
        self.final_norm = nn.LayerNorm(config.n_embd)
        self.head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.head.weight = self.token_embedding.weight
        self.init_weights()

    @torch.no_grad()
    def init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                module.weight.normal_(mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                module.weight.fill_(1.0)
                module.bias.fill_(0.0)

    def blocks(self) -> list[DecoderBlock]:
        return [getattr(self, f"block{i}") for i in range(self.config.n_layer)]

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, cache: KVCache | None = None):
        batch, length = idx.shape
        start = 0 if cache is None else cache.length()
        if start + length > self.config.block_size:
            raise ValueError(f"{start + length} tokens do not fit in block_size {self.config.block_size}")
        x = self.token_embedding(idx)
        if self.position_embedding is not None:
            positions = torch.arange(start, start + length, device=idx.device)
            x = x + self.position_embedding(positions)
        x = self.embedding_dropout(x)
        for layer, block in enumerate(self.blocks()):
            x = block(x, cache, layer)
        logits = self.head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(batch * length, -1), targets.reshape(batch * length))
        return logits, loss

    def num_params(self) -> int:
        unique = {id(p): p.numel() for p in self.parameters()}
        return sum(unique.values())


if __name__ == "__main__":
    for name, (n_layer, n_head, n_embd) in {"S": (2, 2, 64), "M": (4, 4, 128), "L": (6, 6, 192)}.items():
        config = GPTConfig(n_layer=n_layer, n_head=n_head, n_embd=n_embd)
        d = n_embd
        formula = config.vocab_size * d + config.block_size * d + n_layer * (12 * d * d + 4 * d) + 2 * d
        print(f"{name}: num_params {GPT(config).num_params()}, formula {formula}")
