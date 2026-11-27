import sys, json
import numpy as np
from ezr import Tbl, csv, Num


def load(file):
    t = Tbl(csv(file))
    return t


def scores(t, k=10):
    xs = [c for c in t.cols.x if isinstance(c, Num)]
    y = t.cols.y[0]
    idx = [i for i, r in enumerate(t.rows) if r[y.at] != "?"]
    X = np.array([[t.rows[i][c.at] if t.rows[i][c.at] != "?" else c.mu
                   for c in xs] for i in idx], float)
    sd = X.std(0)
    sd[sd == 0] = 1
    X = (X - X.mean(0)) / sd
    Y = np.array([t.rows[i][y.at] for i in idx], float)
    n = len(idx)
    k = min(k, n - 1)
    gsd = Y.std() + 1e-12
    out = np.zeros(n)
    sq = (X ** 2).sum(1)
    for s in range(0, n, 500):
        blk = X[s:s + 500]
        d = sq[s:s + 500, None] + sq[None, :] - 2 * blk @ X.T
        for j in range(blk.shape[0]):
            d[j, s + j] = np.inf
        nb = np.argpartition(d, k - 1, axis=1)[:, :k]
        for j in range(blk.shape[0]):
            v = Y[nb[j]]
            m = np.median(v)
            spread = v.std()
            out[s + j] = abs(Y[s + j] - m) / (spread + 0.1 * gsd)
    return {idx[i]: float(out[i]) for i in range(n)}


def main():
    t = load(sys.argv[1])
    sc = scores(t)
    order = sorted(sc, key=lambda i: -sc[i])
    top = order[:5]
    print("Rows whose bill fits their settings worst (neighbour-based residual):")
    for i in top:
        print(i, round(sc[i], 3), t.rows[i])
    if len(sys.argv) > 2:
        for a in sys.argv[2:]:
            i = int(a)
            print("row", i, "score", round(sc.get(i, float("nan")), 3))
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
