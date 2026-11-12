import math
import torch
import torch.nn as nn
from torch.nn import functional as F
from dataclasses import dataclass


@dataclass
class GPTConfig:
    vocab_size: int = 1024
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1
    ablation: str = "none"


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_size = config.n_embd // config.n_head

        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.attn_dropout = nn.Dropout(config.dropout)

        self.register_buffer(
            "bias",
            torch.tril(torch.ones(config.block_size, config.block_size)).view(
                1, 1, config.block_size, config.block_size
            ),
        )

    def forward(self, x, layer_past=None):
        B, T, C = x.size()

        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)

        # Split into H heads of size d/H
        k = k.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        q = q.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_size).transpose(1, 2)

        if layer_past is not None:
            past_k, past_v = layer_past
            k = torch.cat((past_k, k), dim=-2)
            v = torch.cat((past_v, v), dim=-2)
        present = (k, v)

        total_T = k.size(-2)
        # Scores = QK^T / sqrt(d/H)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_size))

        if layer_past is None:
            att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        else:
            # When using cache, q has length T (usually 1) corresponding to the last T positions of total_T
            mask = self.bias[:, :, total_T - T : total_T, :total_T]
            att = att.masked_fill(mask == 0, float("-inf"))

        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.c_proj(y)
        return y, present


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = F.gelu(x, approximate="tanh")
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)
        self.ablation = config.ablation

    def forward(self, x, layer_past=None):
        if self.ablation == "post_ln":
            # A2 Ablation: Post-LN: x = LN(x + Attn(x)), x = LN(x + MLP(x))
            attn_out, present = self.attn(x, layer_past=layer_past)
            x = self.ln_1(x + attn_out)
            x = self.ln_2(x + self.mlp(x))
        else:
            # Standard Pre-LN: x = x + Attn(LN1(x)), x = x + MLP(LN2(x))
            attn_out, present = self.attn(self.ln_1(x), layer_past=layer_past)
            x = x + attn_out
            x = x + self.mlp(self.ln_2(x))
        return x, present


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=nn.LayerNorm(config.n_embd),
            )
        )

        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.transformer.wte.weight

        self.apply(self._init_weights)

        expected_params = (
            config.vocab_size * config.n_embd
            + config.block_size * config.n_embd
            + config.n_layer * (12 * config.n_embd**2 + 4 * config.n_embd)
            + 2 * config.n_embd
        )
        assert self.num_params() == expected_params, f"Mismatch: {self.num_params()} != {expected_params}"

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)

    def num_params(self) -> int:
        return sum(p.numel() for p in set(self.parameters()))

    def forward(self, idx, targets=None, kv_cache=None):
        device = idx.device
        b, t = idx.size()

        past_length = 0 if kv_cache is None or kv_cache[0] is None else kv_cache[0][0].size(-2)
        assert past_length + t <= self.config.block_size, (
            f"Cannot forward sequence of length {past_length + t}, block size is {self.config.block_size}"
        )

        pos = torch.arange(past_length, past_length + t, dtype=torch.long, device=device)

        tok_emb = self.transformer.wte(idx)
        if self.config.ablation == "no_pos_emb":
            x = self.transformer.drop(tok_emb)
        else:
            pos_emb = self.transformer.wpe(pos)
            x = self.transformer.drop(tok_emb + pos_emb)

        new_kv_cache = []
        for i, block in enumerate(self.transformer.h):
            layer_past = kv_cache[i] if kv_cache is not None else None
            x, present = block(x, layer_past=layer_past)
            new_kv_cache.append(present)

        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        else:
            loss = None

        if kv_cache is not None:
            return logits, loss, new_kv_cache
        return logits, loss


if __name__ == "__main__":
    conf = GPTConfig()
    model = GPT(conf)
    model.eval()
    print(f"Model instantiated successfully with {model.num_params()} unique parameters.")

    dummy_idx = torch.randint(0, conf.vocab_size, (2, conf.block_size))
    dummy_targets = torch.randint(0, conf.vocab_size, (2, conf.block_size))
    logits, loss = model(dummy_idx, dummy_targets)

    # Causality check: changing token at position t must not alter logits before t
    t_test = 10
    modified_idx = dummy_idx.clone()
    modified_idx[:, t_test] = (modified_idx[:, t_test] + 1) % conf.vocab_size
    logits_mod, _ = model(modified_idx)
    assert torch.allclose(logits[:, :t_test, :], logits_mod[:, :t_test, :], atol=1e-5), "Causality check failed!"

    print(f"Logits shape: {list(logits.shape)} | Expected: [2, {conf.block_size}, {conf.vocab_size}]")
    print(f"Loss value: {loss.item():.4f} | Causality check: PASSED")