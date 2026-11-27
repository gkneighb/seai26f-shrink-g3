import sys, json
import numpy as np
from ezr import Tbl, csv, Num

K = 5


def build_x(tbl, rows):
    cols = []
    for c in tbl.cols.x:
        vals = [r[c.at] for r in rows]
        known = [v for v in vals if v != "?"]
        if not known:
            continue
        if isinstance(c, Num):
            lo, hi = min(known), max(known)
            rng = (hi - lo) or 1.0
            cols.append(np.array([0.5 if v == "?" else (v - lo) / rng for v in vals], float))
        else:
            for s in sorted(set(known), key=str):
                cols.append(np.array([0.5 if v == "?" else (1.0 if v == s else 0.0)
                                      for v in vals], float) * 0.7071)
    if not cols:
        return np.zeros((len(rows), 1))
    return np.stack(cols, axis=1)


def main(path, picks=None):
    tbl = Tbl(csv(path))
    rows = tbl.rows
    ys = tbl.cols.y
    ok = [i for i, r in enumerate(rows) if all(r[y.at] != "?" for y in ys)]
    if len(ok) <= K + 1:
        print("Too few scored plans to judge.")
        print("RESULT " + json.dumps({"strange": ok[:5]}))
        return
    X = build_x(tbl, [rows[i] for i in ok])
    Y = np.array([[rows[i][y.at] for y in ys] for i in ok], float)
    lo, hi = Y.min(0), Y.max(0)
    Yn = (Y - lo) / np.where(hi - lo > 0, hi - lo, 1.0)
    n = len(ok)
    sq = (X ** 2).sum(1)
    pred = np.zeros_like(Yn)
    for s in range(0, n, 500):
        e = min(n, s + 500)
        D = sq[s:e, None] + sq[None, :] - 2 * X[s:e] @ X.T
        D = np.maximum(D, 0)
        for j in range(s, e):
            D[j - s, j] = np.inf
        nn = np.argpartition(D, K, axis=1)[:, :K]
        for a in range(e - s):
            idx = nn[a]
            w = 1.0 / (np.sqrt(D[a, idx]) + 1e-3)
            pred[s + a] = (w[:, None] * Yn[idx]).sum(0) / w.sum()
    res = Yn - pred
    sd = res.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    z = res / sd
    score = np.sqrt((z ** 2).mean(1))
    order = sorted(range(n), key=lambda k: (-score[k], ok[k]))
    top = [ok[k] for k in order[:5]]
    print("Plans whose goals least fit their inputs (vs. %d nearest similar plans):" % K)
    for k in order[:5]:
        r = rows[ok[k]]
        vals = ", ".join("%s=%s (expected ~%.3g)" % (y.name, r[y.at],
                         pred[k][j] * (hi[j] - lo[j]) + lo[j]) for j, y in enumerate(ys))
        print("row %d: strangeness %.2f  %s" % (ok[k], score[k], vals))
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
