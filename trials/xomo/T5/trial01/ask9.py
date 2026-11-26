import sys, heapq
from ezr import Tbl, csv, rand


def residuals(t, k=5, cap=800):
    rows = t.rows
    ys = t.cols.y
    ny = [[y.norm(r[y.at]) for y in ys] for r in rows]
    idx = list(range(len(rows)))
    out = []
    for i, r in enumerate(rows):
        if len(idx) > cap:
            cand = [idx[rand(len(idx)) - 1] for _ in range(cap)]
        else:
            cand = idx
        cand = [j for j in cand if j != i]
        near = heapq.nsmallest(k, cand, key=lambda j: t.distx(r, rows[j]))
        s = 0.0
        for c in range(len(ys)):
            v = ny[i][c]
            if v == "?":
                continue
            ns = [ny[j][c] for j in near if ny[j][c] != "?"]
            if not ns:
                continue
            s += (v - sum(ns) / len(ns)) ** 2
        out.append((s, i))
    return out


def main(argv):
    t = Tbl(csv(argv[1]))
    res = residuals(t)
    res.sort(key=lambda p: (-p[0], p[1]))
    top = [i for _, i in res[:5]]
    print("Rows whose goals least fit their neighbours (similar plans):")
    for s, i in res[:5]:
        print("row %d  misfit %.4f" % (i, s))
    print("RESULT " + '{"strange": [' + ", ".join(map(str, top)) + "]}")


if __name__ == "__main__":
    main(sys.argv)
