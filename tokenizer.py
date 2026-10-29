import json

def get_cnt_adj(ids):
    res = {}
    for i in zip(ids, ids[1:]):
        res[i] = res.get(i, 0) + 1
    return res

def merge(ids, target_pair, new_id):
    res = []

    i = 0
    while i < len(ids) - 1:
        if (ids[i], ids[i + 1]) == target_pair:
            res.append(new_id)
            i += 2
        else:
            res.append(ids[i])
            i += 1

    if i < len(ids):
        res.append(ids[i])

    return res

def pick_best_pair(cnt):
    mx = 0
    for i in cnt:
        mx = max(mx, cnt[i])

    mn = None
    
    for i in cnt:
        if cnt[i] != mx:
            continue
        if (mn is None) or (i < mn):
            mn = i
    
    return mn

class BPETokenizer:
    def __init__(self):
        self.merges = []
        self.vocab = {}
        self.flag = False

    def _build_vocab(self):
        self.vocab = {i: bytes([i]) for i in range(256)}
        for k, pair in enumerate(self.merges):
            new_id = 256 + k
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

    def train(self, text, vocab_size):
        self.flag = False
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

    def encode(self, text):
        ids = list(text.encode("utf-8"))
        for k, pair in enumerate(self.merges):
            new_id = 256 + k
            ids = merge(ids, pair, new_id)
        return ids

    def decode(self, ids):
        if not self.flag:
            self._build_vocab()
            self.flag ^= 1

        res = b""
        for i in ids:
            if i not in self.vocab:
                raise ValueError(f"Unknown token id: {i}")
            res += self.vocab[i]
        return res.decode("utf-8")

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"merges" : self.merges}, f)

    @classmethod
    def load(cls, path):
        tok = cls()
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            for i in data["merges"]:
                tok.merges.append(tuple(i))
        return tok

if __name__ == "__main__":
    tok = BPETokenizer()
    tok.train("aaabdaaabac", 259)
    tok.save("test_tok.json")

    tok2 = BPETokenizer.load("test_tok.json")
    print(tok2.merges)
    print(tok2.encode("aaabdaaabac"))
    print(tok2.decode(tok2.encode("ə ")))
    print(tok.merges == tok2.merges)