from __future__ import annotations
import json


def get_cnt_adj(ids: list[int]) -> dict[tuple[int, int], int]:
    res = {}
    for pair in zip(ids, ids[1:]):
        res[pair] = res.get(pair, 0) + 1
    return res


def merge(ids: list[int], target_pair: tuple[int, int], new_id: int) -> list[int]:
    res = []
    i = 0
    n = len(ids)
    p0, p1 = target_pair
    while i < n - 1:
        if ids[i] == p0 and ids[i + 1] == p1:
            res.append(new_id)
            i += 2
        else:
            res.append(ids[i])
            i += 1
    if i < n:
        res.append(ids[i])
    return res


def pick_best_pair(cnt: dict[tuple[int, int], int]) -> tuple[int, int] | None:
    if not cnt:
        return None
    mx = max(cnt.values())
    mn = None
    for pair, c in cnt.items():
        if c == mx:
            if mn is None or pair < mn:
                mn = pair
    return mn


class BPETokenizer:
    def __init__(self) -> None:
        self.merges: list[tuple[int, int]] = []
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    def _build_vocab(self) -> None:
        self.vocab = {i: bytes([i]) for i in range(256)}
        for k, pair in enumerate(self.merges):
            self.vocab[256 + k] = self.vocab[pair[0]] + self.vocab[pair[1]]

    def train(self, text: str, vocab_size: int) -> None:
        self.merges = []
        merge_num = vocab_size - 256
        ids = list(text.encode("utf-8"))

        for k in range(merge_num):
            cnt = get_cnt_adj(ids)
            best = pick_best_pair(cnt)
            if best is None:
                break
            new_id = 256 + k
            ids = merge(ids, best, new_id)
            self.merges.append(best)

        self._build_vocab()

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        for k, pair in enumerate(self.merges):
            new_id = 256 + k
            ids = merge(ids, pair, new_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        if len(self.vocab) != 256 + len(self.merges):
            self._build_vocab()
        res = bytearray()
        for i in ids:
            if i not in self.vocab:
                raise ValueError(f"Unknown token id: {i}")
            res.extend(self.vocab[i])
        return res.decode("utf-8", errors="replace")

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"merges": [list(p) for p in self.merges]}, f)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        tok = cls()
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            tok.merges = [tuple(p) for p in data["merges"]]
        tok._build_vocab()
        return tok


if __name__ == "__main__":
    with open("data/input.txt", "r", encoding="utf-8") as f:
        full_text = f.read()

    split_idx = int(0.9 * len(full_text))
    train_text = full_text[:split_idx]
    val_text = full_text[split_idx:]

    print(f"Total chars: {len(full_text)} | Train chars: {len(train_text)} | Val chars: {len(val_text)}")
    print("Training BPE tokenizer (vocab_size=1024, 768 merges)...")

    tok = BPETokenizer()
    tok.train(train_text, vocab_size=1024)
    tok.save("tokenizer.json")

    tok_loaded = BPETokenizer.load("tokenizer.json")
    assert tok.merges == tok_loaded.merges
    assert tok_loaded.decode(tok_loaded.encode(val_text[:500])) == val_text[:500]

    print("\n First 10 Merges:")
    for k in range(10):
        p0, p1 = tok_loaded.merges[k]
        merged_bytes = tok_loaded.vocab[256 + k]
        print(f"Merge {k} (id {256 + k}): ({p0}, {p1}) -> {repr(merged_bytes.decode('utf-8', errors='replace'))}")

    val_bytes = len(val_text.encode("utf-8"))
    val_ids = tok_loaded.encode(val_text)
    bpt = val_bytes / len(val_ids)
    print(f"\nVal bytes: {val_bytes} | Val tokens: {len(val_ids)} | Bytes-per-token: {bpt:.4f}")