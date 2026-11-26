import sys
import csv
import json

import numpy as np


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def build_features(header, rows, goal_idx):
    cols = [j for j in range(len(header)) if j != goal_idx and not header[j].endswith("X")]
    feats = []
    for j in cols:
        raw = [r[j].strip() if j < len(r) else "?" for r in rows]
        vals = []
        numeric = True
        for v in raw:
            if v == "?":
                vals.append(None)
                continue
            try:
                vals.append(float(v))
            except ValueError:
                numeric = False
                break
        if numeric:
            known = [v for v in vals if v is not None]
            med = float(np.median(known)) if known else 0.0
            feats.append([med if v is None else v for v in vals])
        else:
            cats = {}
            col = []
            for v in raw:
                col.append(cats.setdefault(v, len(cats)))
            feats.append(col)
    X = np.array(feats, dtype=float).T
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return (X - X.mean(axis=0)) / sd


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goal_idx = [j for j, h in enumerate(header) if h.startswith("Aws-theano-")][0]
    X = build_features(header, rows, goal_idx)
    n = len(rows)

    if len(sys.argv) > 2:
        pool = [int(a) for a in sys.argv[2:] if a.strip().lstrip("-").isdigit()]
        pool = [i for i in pool if 0 <= i < n]
    else:
        pool = list(range(n))
    pool = sorted(set(pool))

    labelled = []
    values = {}

    def query(i):
        s = rows[i][goal_idx].strip() if goal_idx < len(rows[i]) else "?"
        try:
            v = float(s)
        except ValueError:
            v = float("inf")
        labelled.append(i)
        values[i] = v

    budget = min(12, len(pool))
    n_init = min(5, budget)

    # farthest-point initial design
    Xp = X[pool]
    center = Xp.mean(axis=0)
    first = pool[int(np.argmin(((Xp - center) ** 2).sum(axis=1)))]
    chosen = [first]
    d = ((X[pool] - X[first]) ** 2).sum(axis=1)
    while len(chosen) < n_init:
        k = int(np.argmax(d))
        chosen.append(pool[k])
        d = np.minimum(d, ((X[pool] - X[pool[k]]) ** 2).sum(axis=1))
    for i in chosen:
        query(i)

    from sklearn.ensemble import RandomForestRegressor

    while len(labelled) < budget:
        ok = [i for i in labelled if np.isfinite(values[i])]
        cand = [i for i in pool if i not in values]
        if len(ok) < 2:
            query(cand[0])
            continue
        y = np.log(np.maximum(np.array([values[i] for i in ok]), 1e-9))
        rf = RandomForestRegressor(n_estimators=200, random_state=len(labelled), min_samples_leaf=1)
        rf.fit(X[ok], y)
        preds = np.array([t.predict(X[cand]) for t in rf.estimators_])
        score = preds.mean(axis=0) - 1.0 * preds.std(axis=0)
        query(cand[int(np.argmin(score))])

    picks = sorted(labelled, key=lambda i: values[i])
    print("Labelled (ran) %d setups; best first by observed bill:" % len(labelled))
    for i in picks:
        print("  row %d: %s" % (i, values[i]))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
