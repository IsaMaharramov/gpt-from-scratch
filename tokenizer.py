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

    def train(self, text, vocab_size):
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

if __name__ == "__main__":
    tok = BPETokenizer()
    tok.train("aaabdaaabac", 259) # 256 + 3
    print(tok.merges)
    print(tok.encode("aaab"))
    print(tok.encode("aaabdaaabac"))
    print(tok.encode("hello"))