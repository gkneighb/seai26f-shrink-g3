import sys, json
from ezr import Tbl, csv


def num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def scores(tbl, k=5):
    goal = tbl.cols.y[0]
    idx = [i for i, r in enumerate(tbl.rows) if num(r[goal.at])]
    xs = [c for c in tbl.cols.x]
    vecs = []
    for i in idx:
        r = tbl.rows[i]
        vecs.append([r[c.at] if num(r[c.at]) else 0.0 for c in xs])
    m = len(xs)
    lo = [min(v[j] for v in vecs) for j in range(m)]
    hi = [max(v[j] for v in vecs) for j in range(m)]
    sc = [(hi[j] - lo[j]) or 1.0 for j in range(m)]
    vecs = [[(v[j] - lo[j]) / sc[j] for j in range(m)] for v in vecs]
    ys = [tbl.rows[i][goal.at] for i in idx]
    n = len(ys)
    mu = sum(ys) / n
    sd = (sum((y - mu) ** 2 for y in ys) / max(1, n - 1)) ** 0.5 or 1.0
    res = []
    try:
        import numpy as np
        X = np.array(vecs)
        Y = np.array(ys, dtype=float)
        for a in range(n):
            d = np.abs(X - X[a]).sum(axis=1)
            d[a] = np.inf
            near = np.argsort(d, kind="stable")[:k]
            w = 1.0 / (d[near] + 1e-3)
            p = float((w * Y[near]).sum() / w.sum())
            res.append(abs(ys[a] - p) / sd)
    except ImportError:
        for a in range(n):
            va = vecs[a]
            ds = []
            for b in range(n):
                if b != a:
                    ds.append((sum(abs(p - q) for p, q in zip(va, vecs[b])), b))
            ds.sort()
            near = ds[:k]
            ws = [1.0 / (d + 1e-3) for d, _ in near]
            p = sum(w * ys[b] for w, (_, b) in zip(ws, near)) / sum(ws)
            res.append(abs(ys[a] - p) / sd)
    return idx, res, ys


def main(path, picks=None):
    tbl = Tbl(csv(path))
    idx, res, ys = scores(tbl)
    order = sorted(range(len(idx)), key=lambda a: -res[a])[:5]
    strange = [idx[a] for a in order]
    print("Runs whose bill least fits their settings (compared with similar configs):")
    for a in order:
        print("row", idx[a], "bill", ys[a], "misfit (sd units) %.3f" % res[a])
    print("RESULT " + json.dumps({"strange": strange}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
