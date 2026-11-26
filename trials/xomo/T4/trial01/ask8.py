import sys
import json
import numpy as np

from ask1 import load, goal_indices, to_num
from ask2 import build, vec


def col(header, name):
    return header.index(name) if name in header else None


def prep(header, data):
    gi, feat = build(header, data)
    ri = col(header, "RISKS-")
    X = np.array([[np.nan if v is None else v for v in vec(r, feat)] for r in data], float)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xf = np.where(np.isnan(X), med, X)
    y = np.array([to_num(r[ri]) if ri < len(r) and to_num(r[ri]) is not None else np.nan
                  for r in data], float)
    return feat, ri, Xf, y


def candidates(Xf, j):
    u = np.unique(Xf[:, j])
    if len(u) > 12:
        u = np.unique(np.quantile(Xf[:, j], np.linspace(0, 1, 13)))
    return u


def solve(header, data, row):
    feat, ri, Xf, y = prep(header, data)
    known = ~np.isnan(y)
    thr = float(np.quantile(y[known], 0.75))
    from sklearn.ensemble import RandomForestRegressor
    m = RandomForestRegressor(n_estimators=200, random_state=0, min_samples_leaf=2)
    m.fit(Xf[known], y[known])
    x0 = Xf[row].copy()
    base = float(m.predict(x0.reshape(1, -1))[0])
    actual = y[row]
    rng = Xf.max(axis=0) - Xf.min(axis=0)
    rng = np.where(rng == 0, 1.0, rng)
    cands = [[v for v in candidates(Xf, j) if v != x0[j]] for j in range(len(feat))]

    def dist(j, v):
        return abs(v - x0[j]) / rng[j]

    opts = []
    rows, meta = [], []
    for j in range(len(feat)):
        for v in cands[j]:
            x = x0.copy(); x[j] = v
            rows.append(x); meta.append(((j, v),))
    p = m.predict(np.array(rows)) if rows else []
    singles = [(sum(dist(j, v) for j, v in mt), mt, pp) for mt, pp in zip(meta, p)]
    ok = [s for s in singles if s[2] < thr]
    best = None
    if ok:
        best = min(ok, key=lambda s: s[0])
    else:
        # pairs among the most helpful columns
        bycol = {}
        for d, mt, pp in singles:
            j = mt[0][0]
            if j not in bycol or pp < bycol[j][2]:
                bycol[j] = (d, mt, pp)
        top = sorted(bycol, key=lambda j: bycol[j][2])[:8]
        rows, meta = [], []
        for a in range(len(top)):
            for b in range(a + 1, len(top)):
                for v in cands[top[a]]:
                    for w in cands[top[b]]:
                        x = x0.copy(); x[top[a]] = v; x[top[b]] = w
                        rows.append(x); meta.append(((top[a], v), (top[b], w)))
        if rows:
            p = m.predict(np.array(rows))
            pr = [(sum(dist(j, v) for j, v in mt), mt, pp) for mt, pp in zip(meta, p)]
            ok = [s for s in pr if s[2] < thr]
            if ok:
                best = min(ok, key=lambda s: s[0])
        if best is None:
            # greedy descent
            x = x0.copy(); chosen = {}
            cur = base
            for _ in range(len(feat)):
                bs = None
                for j in range(len(feat)):
                    for v in cands[j]:
                        xx = x.copy(); xx[j] = v
                        pp = float(m.predict(xx.reshape(1, -1))[0])
                        if bs is None or pp < bs[0]:
                            bs = (pp, j, v)
                if bs is None or bs[0] >= cur - 1e-9:
                    break
                cur, j, v = bs
                x[j] = v; chosen[j] = v
                if cur < thr:
                    break
            mt = tuple((j, v) for j, v in chosen.items())
            best = (sum(dist(j, v) for j, v in mt), mt, cur)
    return thr, base, actual, x0, feat, best


def main():
    header, data = load(sys.argv[1])
    row = int(sys.argv[2])
    thr, base, actual, x0, feat, best = solve(header, data, row)
    print("Row %d: riskiest quarter means RISKS- >= about %.3f." % (row, thr))
    if not np.isnan(actual):
        print("  Its RISKS- is %.3f; model-predicted %.3f." % (actual, base))
    else:
        print("  Model-predicted RISKS- is %.3f." % base)
    changes = {}
    if best and best[1]:
        for j, v in best[1]:
            v = float(v)
            if v == int(v):
                v = int(v)
            changes[header[feat[j]]] = v
        print("Smallest change found (predicted RISKS- %.3f, below the threshold):" % best[2])
        for j, v in best[1]:
            print("  %s: %s -> %s" % (header[feat[j]], round(float(x0[j]), 4), round(float(v), 4)))
    else:
        print("No change found.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
