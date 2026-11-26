import sys
import csv
import json
import numpy as np
from sklearn.ensemble import RandomForestRegressor

BUDGET = 12


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    goal_idx = header.index("Aws-theano-")
    feat_idx = [i for i, h in enumerate(header)
                if i != goal_idx and not h.endswith("X")]

    def num(s):
        try:
            return float(s)
        except ValueError:
            return float("nan")

    X = np.array([[num(r[i]) for i in feat_idx] for r in rows], dtype=float)
    goals = [num(r[goal_idx]) for r in rows]
    return header, X, goals


def prepare(X):
    X = X.copy()
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    idx = np.where(np.isnan(X))
    X[idx] = med[idx[1]]
    sd = X.std(axis=0)
    sd[sd == 0] = 1
    return (X - X.mean(axis=0)) / sd


def initial_design(Z, k):
    c = Z.mean(axis=0)
    chosen = [int(np.argmin(((Z - c) ** 2).sum(axis=1)))]
    d = ((Z - Z[chosen[0]]) ** 2).sum(axis=1)
    while len(chosen) < k:
        j = int(np.argmax(d))
        chosen.append(j)
        d = np.minimum(d, ((Z - Z[j]) ** 2).sum(axis=1))
    return chosen


def main():
    path = sys.argv[1]
    header, X, goals = load(path)
    Z = prepare(X)
    n = len(Z)
    observed = {}

    def look(i):
        # the only place goals are read (costs money)
        observed[i] = goals[i]

    for i in initial_design(Z, min(6, n)):
        if len(observed) < BUDGET:
            look(i)

    bad = set()
    while len(observed) < min(BUDGET, n):
        ids = [i for i in observed if not np.isnan(observed[i])]
        if len(ids) < 2:
            rest = [i for i in range(n) if i not in observed]
            look(rest[0])
            continue
        y = np.array([observed[i] for i in ids])
        model = RandomForestRegressor(n_estimators=200, random_state=0)
        model.fit(Z[ids], y)
        cand = [i for i in range(n) if i not in observed]
        if not cand:
            break
        pred = model.predict(Z[cand])
        order = np.argsort(pred)
        take = min(2, BUDGET - len(observed))
        for j in order[:take]:
            look(cand[int(j)])

    valid = sorted((i for i in observed if not np.isnan(observed[i])),
                   key=lambda i: observed[i])
    picks = valid[:BUDGET]
    print("Recommended training runs (row numbers, cheapest observed first):")
    for i in picks:
        print(f"  row {i}: bill {observed[i]:.4f}")
    print(f"Cheapest setup found: row {picks[0]} with bill {observed[picks[0]]:.4f}")
    print("RESULT " + json.dumps({"labelled": sorted(observed.keys()),
                                  "picks": picks}))


if __name__ == "__main__":
    main()
