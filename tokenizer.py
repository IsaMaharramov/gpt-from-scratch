def get_cnt_adj(ids):
    res = {}
    for i in zip(ids, ids[1:]):
        res[i] = res.get(i, 0) + 1
    return res

if __name__ == "__main__":
    print(get_cnt_adj([1, 2, 1, 2, 3]))