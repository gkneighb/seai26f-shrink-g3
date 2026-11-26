import sys, json
from ezr import Tbl, csv

K = 5


def main(path, rows_wanted=None):
    tbl = Tbl(csv(path))
    rows = tbl.rows
    ys = tbl.cols.y
    known = [i for i, r in enumerate(rows)
             if all(r[y.at] != "?" for y in ys)]
    scores = {}
    for i in known:
        r = rows[i]
        ds = sorted((tbl.distx(r, rows[j]), j) for j in known if j != i)[:K]
        if not ds:
            continue
        ws = [1.0 / (d + 1e-3) for d, _ in ds]
        tot = sum(ws)
        err = 0.0
        for y in ys:
            p = sum(w * rows[j][y.at] for w, (_, j) in zip(ws, ds)) / tot
            err += abs(y.norm(r[y.at]) - y.norm(p))
        scores[i] = err / len(ys)
    order = sorted(scores, key=lambda i: (-scores[i], i))
    top = order[:5]
    print("Plans whose goal numbers least fit their neighbours' (most similar plans):")
    for i in top:
        print("row %d  misfit=%.4f" % (i, scores[i]))
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
