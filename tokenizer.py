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


if __name__ == "__main__":
    ids = [1, 2, 3, 5, 10, 8, 9, 8, 2, 1, 9, 1, 2, 3]
    merges = []
    num_merges = 3

    for k in range(num_merges):
        cnt = get_cnt_adj(ids)
        best = pick_best_pair(cnt)
        if best is None:
            break
        new_id = 256 + k
        ids = merge(ids, best, new_id)
        merges.append(best)

    print("merges:", merges)
    print("ids:", ids)

