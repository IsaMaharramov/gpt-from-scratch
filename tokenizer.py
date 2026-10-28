def get_cnt_adj(ids):
    res = {}
    for i in zip(ids, ids[1:]):
        res[i] = res.get(i, 0) + 1
    return res

tokens = {}

def merge(ids, new_id):
    cnt = get_cnt_adj(ids)
    mx = 0
    for i in cnt:
        mx = max(mx, cnt[i])

    if mx <= 1:
        return ids

    flag = False

    for i in cnt:
        if cnt[i] != mx:
            continue
        if not flag:
            flag ^= 1
            mn = i
        if i < mn:
            mn = i

    tokens[mn] = new_id

    res = []

    i = 0
    while i < len(ids) - 1:
        if (ids[i], ids[i + 1]) == mn:
            res.append(new_id)
            i += 2
        else:
            res.append(ids[i])
            i += 1

    if i < len(ids):
        res.append(ids[i])

    return merge(res, new_id + 1)

if __name__ == "__main__":
    for i in range(1, 256):
        tokens[i] = i

    _ = merge([1, 2, 3, 5, 10, 8, 9, 8, 2, 1, 9, 1, 2, 3], 256)

    print(tokens)
