import sys
from ezr import csv, Tbl, shuffle, srand


def load(path):
    return Tbl(csv(path))


def goal_vec(t, r):
    out = []
    for y in t.cols.y:
        v = r[y.at]
        out.append(0.5 if v == "?" else y.norm(v))
    return out


def scores(t, k=10, cap=1500):
    rows = t.rows
    n = len(rows)
    ys = [goal_vec(t, r) for r in rows]
    idx = list(range(n))
    pool = idx if n <= cap else sorted(shuffle(idx)[:cap])
    out = []
    for i in range(n):
        ds = []
        for j in pool:
            if j != i:
                ds.append((t.distx(rows[i], rows[j]), j))
        ds.sort()
        nb = ds[:k]
        if not nb:
            out.append(0)
            continue
        w = [1 / (d + 1e-3) for d, _ in nb]
        sw = sum(w)
        err = 0
        for g in range(len(ys[i])):
            m = sum(wi * ys[j][g] for wi, (_, j) in zip(w, nb)) / sw
            err += (ys[i][g] - m) ** 2
        out.append((err / max(1, len(ys[i]))) ** 0.5)
    return out


def main():
    import json
    srand(1)
    t = load(sys.argv[1])
    sc = scores(t)
    order = sorted(range(len(sc)), key=lambda i: -sc[i])
    top = order[:5]
    print("Rows whose goals disagree most with those of similar plans:")
    for i in top:
        print("row %d  misfit %.3f" % (i, sc[i]))
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
