import sys, json
from ezr import Tbl, csv

K = 5


def main(path):
    t = Tbl(csv(path))
    rows = t.rows
    ys = t.cols.y
    known = [i for i, r in enumerate(rows)
             if all(r[c.at] != "?" for c in ys)]
    sds = {c.at: (c.div() or 1.0) for c in ys}
    scores = []
    for i in known:
        r = rows[i]
        ds = sorted((t.distx(r, rows[j]), j) for j in known if j != i)[:K]
        if not ds:
            continue
        ws = [(1.0 / (d + 1e-3), j) for d, j in ds]
        tot = sum(w for w, _ in ws)
        err = 0.0
        for c in ys:
            p = sum(w * rows[j][c.at] for w, j in ws) / tot
            err += ((r[c.at] - p) / sds[c.at]) ** 2
        scores.append((err ** 0.5, i))
    scores.sort(key=lambda a: (-a[0], a[1]))
    top = scores[:5]
    print("Plans whose goals least fit their inputs (neighbour-based misfit):")
    for s, i in top:
        print("  row %d: misfit %.3f, goals %s" %
              (i, s, [rows[i][c.at] for c in ys]))
    return [i for _, i in top]


if __name__ == "__main__":
    res = main(sys.argv[1])
    print("RESULT " + json.dumps({"strange": res}))
