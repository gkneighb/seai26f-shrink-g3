import csv
import json
import sys

import numpy as np
from sklearn.ensemble import RandomForestRegressor

BUDGET = 12


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def build_features(header, rows, feat_idx):
    cols = []
    for j in feat_idx:
        raw = [r[j].strip() if j < len(r) else "?" for r in rows]
        vals = []
        numeric = True
        for v in raw:
            if v == "?":
                vals.append(np.nan)
                continue
            try:
                vals.append(float(v))
            except ValueError:
                numeric = False
                break
        if not numeric:
            cats = {}
            vals = []
            for v in raw:
                if v == "?":
                    vals.append(np.nan)
                else:
                    vals.append(float(cats.setdefault(v, len(cats))))
        a = np.array(vals, dtype=float)
        if np.all(np.isnan(a)):
            a = np.zeros(len(a))
        a[np.isnan(a)] = np.nanmedian(a)
        sd = a.std()
        a = (a - a.mean()) / (sd if sd > 0 else 1.0)
        cols.append(a)
    return np.column_stack(cols) if cols else np.zeros((len(rows), 1))


def main():
    path = sys.argv[1]
    header, rows = load(path)
    n = len(rows)
    goal_idx = [i for i, h in enumerate(header) if h and h[-1] in "+-"]
    goal_idx = [i for i in goal_idx if header[i][0].isupper() or True]
    ignore = {i for i, h in enumerate(header) if h and h[-1] == "X"}
    feat_idx = [i for i in range(len(header)) if i not in goal_idx and i not in ignore]
    X = build_features(header, rows, feat_idx)

    pool = list(range(n))
    if len(sys.argv) > 2:
        try:
            sel = [int(a) for a in sys.argv[2:]]
            sel = [s for s in sel if 0 <= s < n]
            if sel:
                pool = sorted(set(sel))
        except ValueError:
            pass

    g = goal_idx[0]
    sign = 1.0 if header[g].endswith("-") else -1.0  # minimise sign*value

    labelled = {}

    def look(i):
        # the only place goal values are read
        try:
            v = float(rows[i][g])
        except (ValueError, IndexError):
            v = float("nan")
        labelled[i] = sign * v
        return labelled[i]

    budget = min(BUDGET, len(pool))
    n_init = min(4, budget)
    Xp = X[pool]
    center = Xp.mean(axis=0)
    first = pool[int(np.argmin(((Xp - center) ** 2).sum(axis=1)))]
    look(first)
    while len(labelled) < n_init:
        L = X[list(labelled)]
        best, bd = None, -1.0
        for i in pool:
            if i in labelled:
                continue
            d = np.min(((L - X[i]) ** 2).sum(axis=1))
            if d > bd:
                best, bd = i, d
        look(best)

    while len(labelled) < budget:
        ids = [i for i in labelled if np.isfinite(labelled[i])]
        cand = [i for i in pool if i not in labelled]
        if not cand:
            break
        if len(ids) < 2:
            look(cand[0])
            continue
        y = np.array([labelled[i] for i in ids])
        m = RandomForestRegressor(n_estimators=200, random_state=0, min_samples_leaf=1)
        m.fit(X[ids], y)
        Xc = X[cand]
        preds = np.array([t.predict(Xc) for t in m.estimators_])
        mu, sd = preds.mean(axis=0), preds.std(axis=0)
        score = mu - 1.0 * sd
        look(cand[int(np.argmin(score))])

    ok = sorted([i for i in labelled if np.isfinite(labelled[i])], key=lambda i: labelled[i])
    picks = ok[:BUDGET]
    print("Looked at %d training setups (rows): %s" % (len(labelled), sorted(labelled)))
    print("Recommended runs, cheapest first:")
    for i in picks:
        print("  row %d: %s = %s" % (i, header[g], rows[i][g]))
    if picks:
        print("Cheapest found: row %d" % picks[0])
    print("RESULT " + json.dumps({"labelled": sorted(labelled), "picks": picks}))


if __name__ == "__main__":
    main()
