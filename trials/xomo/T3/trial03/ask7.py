import csv
import json
import sys

import numpy as np
from sklearn.ensemble import RandomForestRegressor


def load(path, only=None):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def build(header, rows):
    feats, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append(i)
        else:
            feats.append(i)
    cols = []
    for i in feats:
        vals = [r[i].strip() if i < len(r) else "?" for r in rows]
        if header[i][0].isupper():
            nums = []
            for v in vals:
                try:
                    nums.append(float(v))
                except ValueError:
                    nums.append(np.nan)
            a = np.array(nums)
            if np.all(np.isnan(a)):
                continue
            a = np.where(np.isnan(a), np.nanmedian(a), a)
            rng = a.max() - a.min()
            cols.append((a - a.min()) / rng if rng > 0 else np.zeros(len(a)))
        else:
            cats = sorted(set(v for v in vals if v != "?"))
            for c in cats:
                cols.append(np.array([1.0 if v == c else 0.0 for v in vals]))
    X = np.column_stack(cols) if cols else np.zeros((len(rows), 1))
    return X, goals


def get_goals(header, rows, goals, k):
    out = []
    for g in goals:
        try:
            v = float(rows[k][g])
        except (ValueError, IndexError):
            v = np.nan
        if header[g].endswith("+"):
            v = -v
        out.append(v)
    return out


def scores(Y):
    Y = np.array(Y, dtype=float)
    Y = np.where(np.isnan(Y), np.nanmax(Y, axis=0) if Y.size else 0, Y)
    lo, hi = Y.min(axis=0), Y.max(axis=0)
    rng = np.where(hi - lo > 0, hi - lo, 1)
    return ((Y - lo) / rng).mean(axis=1)


def main():
    path = sys.argv[1]
    header, rows = load(path)
    n = len(rows)
    cand = list(range(n))
    if len(sys.argv) > 2:
        sel = []
        for a in sys.argv[2:]:
            for t in a.replace(",", " ").split():
                if t.isdigit() and int(t) < n:
                    sel.append(int(t))
        if sel:
            cand = sorted(set(sel))
    X, goals = build(header, rows)
    budget = min(12, len(cand))
    rng = np.random.RandomState(0)

    labelled, Y = [], []

    def label(k):
        labelled.append(k)
        Y.append(get_goals(header, rows, goals, k))

    # initial: farthest-point sampling
    Xc = X[cand]
    center = Xc.mean(axis=0)
    first = cand[int(np.argmin(((Xc - center) ** 2).sum(axis=1)))]
    label(first)
    n_init = min(5, budget)
    while len(labelled) < n_init:
        d = np.min([((Xc - X[l]) ** 2).sum(axis=1) for l in labelled], axis=0)
        label(cand[int(np.argmax(d))])

    def fit():
        s = scores(Y)
        m = RandomForestRegressor(n_estimators=100, random_state=0, min_samples_leaf=1)
        m.fit(X[labelled], s)
        return m, s

    while len(labelled) < budget:
        m, s = fit()
        per = np.array([t.predict(Xc) for t in m.estimators_])
        acq = per.mean(axis=0) - 0.5 * per.std(axis=0)
        for l in labelled:
            acq[cand.index(l)] = np.inf
        label(cand[int(np.argmin(acq))])

    m, s = fit()
    pred = m.predict(Xc)
    rank = {}
    for i, k in enumerate(cand):
        rank[k] = pred[i]
    for l, sc in zip(labelled, s):
        rank[l] = sc
    picks = sorted(cand, key=lambda k: rank[k])[:12]

    print("Recommended plans for full cost review (best first):")
    for k in picks:
        tag = "reviewed goals" if k in labelled else "predicted"
        print(f"  row {k}: score {rank[k]:.3f} ({tag})")
    print(f"Goals were looked at for {len(labelled)} rows.")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
