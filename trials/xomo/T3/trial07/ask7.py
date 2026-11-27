import sys
import csv
import json
import numpy as np
from sklearn.ensemble import RandomForestRegressor


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if any(c.strip() for c in r)]
    return header, rows


def build(header, rows):
    feats, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h[-1] in "+-":
            goals.append(i)
        else:
            feats.append(i)
    cols = []
    for i in feats:
        raw = [(r[i].strip() if i < len(r) else "?") for r in rows]
        if header[i][0].isupper():
            vals = []
            for v in raw:
                try:
                    vals.append(float(v))
                except ValueError:
                    vals.append(np.nan)
            a = np.array(vals)
            if np.all(np.isnan(a)):
                a = np.zeros(len(a))
            a = np.where(np.isnan(a), np.nanmedian(a), a)
            rng = a.max() - a.min()
            a = (a - a.min()) / rng if rng > 0 else np.zeros(len(a))
            cols.append(a)
        else:
            cats = sorted(set(raw))
            cols.append(np.array([cats.index(v) for v in raw], float) / max(1, len(cats) - 1))
    X = np.column_stack(cols) if cols else np.zeros((len(rows), 1))
    return X, goals


def goal_values(rows, idx, goals, header):
    out = []
    for g in goals:
        v = float(rows[idx][g])
        out.append(v if header[g].endswith("-") else -v)
    return out


def scores(G):
    G = np.array(G, float)
    lo, hi = G.min(0), G.max(0)
    rng = np.where(hi - lo > 0, hi - lo, 1)
    return (((G - lo) / rng) ** 2).sum(1) ** 0.5


def main(path):
    header, rows = load(path)
    n = len(rows)
    X, goals = build(header, rows)
    budget = min(12, n)
    labelled = []
    cache = {}

    def look(i):
        labelled.append(i)
        cache[i] = goal_values(rows, i, goals, header)

    # initial: farthest-first from the point nearest the centroid
    c = X.mean(0)
    first = int(np.argmin(((X - c) ** 2).sum(1)))
    look(first)
    d = ((X - X[first]) ** 2).sum(1)
    for _ in range(min(4, budget) - 1):
        j = int(np.argmax(d))
        look(j)
        d = np.minimum(d, ((X - X[j]) ** 2).sum(1))

    while len(labelled) < budget:
        y = scores([cache[i] for i in labelled])
        rf = RandomForestRegressor(n_estimators=100, random_state=len(labelled), min_samples_leaf=1)
        rf.fit(X[labelled], y)
        preds = np.array([t.predict(X) for t in rf.estimators_])
        acq = preds.mean(0) - 0.5 * preds.std(0)
        acq[labelled] = np.inf
        look(int(np.argmin(acq)))

    y = scores([cache[i] for i in labelled])
    rf = RandomForestRegressor(n_estimators=200, random_state=0)
    rf.fit(X[labelled], y)
    pred = rf.predict(X)
    est = pred.copy()
    for k, i in enumerate(labelled):
        est[i] = y[k]
    picks = [int(i) for i in np.argsort(est, kind="stable")[:12]]

    print("Recommended plans to send for full cost review (best first):")
    for i in picks:
        tag = "evaluated" if i in cache else "predicted"
        print(f"  row {i} ({tag}, score {est[i]:.3f})")
    print(f"Goals were inspected for {len(labelled)} rows.")
    print("RESULT " + json.dumps({"labelled": [int(i) for i in labelled], "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1])
