import sys
import csv
import json
import itertools
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

GOAL = "Aws-theano-"


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def to_float(s):
    s = s.strip()
    if s == "?" or s == "":
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def candidates(col, cur, k=12):
    u = np.unique(col[~np.isnan(col)])
    if len(u) > k:
        u = np.unique(np.quantile(col[~np.isnan(col)], np.linspace(0, 1, k)))
    return [float(v) for v in u if v != cur]


def fmt(v):
    return int(v) if float(v).is_integer() else round(float(v), 6)


def analyse(path, row_idx):
    header, rows = load(path)
    gi = header.index(GOAL)
    in_idx = [i for i, h in enumerate(header) if i != gi and not h.endswith("X")]
    names = [header[i] for i in in_idx]
    X = np.array([[to_float(r[i]) if i < len(r) else np.nan for i in in_idx] for r in rows])
    y = np.array([to_float(r[gi]) if gi < len(r) else np.nan for r in rows])

    med_cols = np.nanmedian(X, axis=0)
    med_cols = np.where(np.isnan(med_cols), 0, med_cols)
    Xf = np.where(np.isnan(X), med_cols, X)
    ok = ~np.isnan(y)
    median = float(np.median(y[ok]))
    sd = Xf.std(axis=0)
    sd[sd == 0] = 1.0

    model = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                                      subsample=0.8, random_state=0)
    model.fit(Xf[ok], y[ok])

    x0 = Xf[row_idx].copy()
    actual = y[row_idx]
    base_pred = float(model.predict(x0[None])[0])
    print(f"Row {row_idx}: actual bill {actual:.4f}, model estimate {base_pred:.4f}, "
          f"typical (median) {median:.4f}")
    if not np.isnan(actual) and actual <= median:
        print("This config is already at or under the typical run; no change needed.")
        return {}

    cands = [candidates(Xf[:, j], x0[j]) for j in range(len(names))]
    margin = 0.0
    best = None
    for size in (1, 2, 3):
        kk = 12 if size < 3 else 6
        pool = []
        for combo in itertools.combinations(range(len(names)), size):
            cl = []
            for j in combo:
                c = cands[j]
                if len(c) > kk:
                    c = sorted(c, key=lambda v: abs(v - x0[j]))[:kk]
                cl.append(c)
            for vals in itertools.product(*cl):
                pool.append((combo, vals))
        if not pool:
            continue
        M = np.tile(x0, (len(pool), 1))
        dist = np.zeros(len(pool))
        for n, (combo, vals) in enumerate(pool):
            for j, v in zip(combo, vals):
                M[n, j] = v
                dist[n] += abs(v - x0[j]) / sd[j]
        p = model.predict(M)
        good = np.where(p < median - margin)[0]
        if len(good):
            n = good[np.argmin(dist[good])]
            best = (pool[n], float(p[n]))
            break

    if best is None:
        print("No small change found that brings the estimate under the typical cost.")
        return {}
    (combo, vals), p = best
    changes = {names[j]: fmt(v) for j, v in zip(combo, vals)}
    for j, v in zip(combo, vals):
        print(f"Change {names[j]}: {fmt(x0[j])} -> {fmt(v)}")
    print(f"Estimated bill after change: {p:.4f} (typical {median:.4f})")
    return changes


def main():
    path = sys.argv[1]
    row = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    changes = analyse(path, row)
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
