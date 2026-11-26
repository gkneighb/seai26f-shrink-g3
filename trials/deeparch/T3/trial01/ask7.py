import sys
import csv
import json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def to_float(s):
    s = s.strip()
    if s == "?" or s == "":
        return np.nan
    try:
        return float(s)
    except ValueError:
        return None


def build(header, rows):
    goal_idx = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feat_idx = [i for i in range(len(header)) if i not in goal_idx and i not in ignore]
    cols = []
    for i in feat_idx:
        vals = [r[i].strip() if i < len(r) else "?" for r in rows]
        fl = [to_float(v) for v in vals]
        if all(v is not None for v in fl):
            cols.append(np.array(fl, dtype=float))
        else:
            cats = sorted({v for v in vals if v != "?"})
            m = {c: k for k, c in enumerate(cats)}
            cols.append(np.array([m.get(v, np.nan) for v in vals], dtype=float))
    X = np.column_stack(cols)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    idx = np.where(np.isnan(X))
    X[idx] = med[idx[1]]
    sd = X.std(axis=0)
    sd[sd == 0] = 1
    Xs = (X - X.mean(axis=0)) / sd
    g = goal_idx[0]
    sign = 1.0 if header[g].endswith("-") else -1.0  # minimise sign*value
    goals = np.array([to_float(r[g]) if g < len(r) else np.nan for r in rows], dtype=float)
    goals = np.where(np.isnan(goals), np.nan, goals)
    return Xs, goals * sign, header[g]


def farthest_points(X, k, rng):
    n = len(X)
    chosen = [int(np.argmin(((X - X.mean(0)) ** 2).sum(1)))]
    d = ((X - X[chosen[0]]) ** 2).sum(1)
    while len(chosen) < k:
        j = int(np.argmax(d))
        chosen.append(j)
        d = np.minimum(d, ((X - X[j]) ** 2).sum(1))
    return chosen


def main():
    path = sys.argv[1]
    header, rows = load(path)
    X, hidden, gname = build(header, rows)
    n = len(X)
    budget = min(12, n)
    rng = np.random.RandomState(0)
    labelled = []
    y = {}

    def look(i):
        if i not in y:
            labelled.append(i)
            y[i] = hidden[i]
        return y[i]

    for i in farthest_points(X, min(5, budget), rng):
        look(i)

    from sklearn.ensemble import RandomForestRegressor
    while len(labelled) < budget:
        ids = [i for i in labelled if not np.isnan(y[i])]
        yy = np.array([y[i] for i in ids])
        # work in log space for positive costs (bills)
        t = np.log(np.abs(yy) + 1e-9) if np.all(yy > 0) else yy
        rf = RandomForestRegressor(n_estimators=200, random_state=0, min_samples_leaf=1)
        rf.fit(X[ids], t)
        preds = np.array([e.predict(X) for e in rf.estimators_])
        mu, sd = preds.mean(0), preds.std(0)
        score = mu - 1.0 * sd
        score[labelled] = np.inf
        look(int(np.argmin(score)))

    order = sorted([i for i in labelled if not np.isnan(y[i])], key=lambda i: y[i])
    picks = order + [i for i in labelled if i not in order]
    print("Looked at %d of %d setups; recommended runs, cheapest first:" % (len(labelled), n))
    for i in picks:
        print("row %d  %s = %s" % (i, gname, rows[i][header.index(gname)]))
    print("RESULT " + json.dumps({"labelled": [int(i) for i in labelled],
                                  "picks": [int(i) for i in picks]}))


if __name__ == "__main__":
    main()
