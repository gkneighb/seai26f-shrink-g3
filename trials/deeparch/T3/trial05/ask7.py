import csv
import json
import sys

import numpy as np
from sklearn.ensemble import RandomForestRegressor

BUDGET = 12
GOAL = "Aws-theano-"


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    gi = header.index(GOAL)
    feats = [i for i, h in enumerate(header) if i != gi and not h.endswith("X")]
    X = np.full((len(rows), len(feats)), np.nan)
    goals = np.full(len(rows), np.nan)
    for n, row in enumerate(rows):
        for j, i in enumerate(feats):
            try:
                X[n, j] = float(row[i])
            except (ValueError, IndexError):
                pass
        try:
            goals[n] = float(row[gi])
        except (ValueError, IndexError):
            pass
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    idx = np.where(np.isnan(X))
    X[idx] = med[idx[1]]
    sd = X.std(axis=0)
    sd[sd == 0] = 1
    Z = (X - X.mean(axis=0)) / sd
    return header, Z, goals


def fit_predict(Z, lab, y):
    m = RandomForestRegressor(n_estimators=200, random_state=0, min_samples_leaf=1)
    m.fit(Z[lab], y)
    preds = np.array([t.predict(Z) for t in m.estimators_])
    return preds.mean(axis=0), preds.std(axis=0)


def run(path):
    header, Z, goals = load(path)
    n = len(Z)
    budget = min(BUDGET, n)
    labelled = []
    values = {}

    def look(i):
        if i in values or len(labelled) >= budget:
            return
        labelled.append(i)
        values[i] = goals[i]

    # initial design: farthest-point sampling
    rng = np.random.RandomState(0)
    n_init = min(5, budget)
    first = int(rng.randint(n))
    chosen = [first]
    d = np.linalg.norm(Z - Z[first], axis=1)
    while len(chosen) < n_init:
        nxt = int(np.argmax(d))
        chosen.append(nxt)
        d = np.minimum(d, np.linalg.norm(Z - Z[nxt], axis=1))
    for i in chosen:
        look(i)

    while len(labelled) < budget:
        ok = [i for i in labelled if not np.isnan(values[i])]
        if len(ok) < 2:
            rest = [i for i in range(n) if i not in values]
            if not rest:
                break
            look(int(rng.choice(rest)))
            continue
        y = np.array([values[i] for i in ok])
        mu, sg = fit_predict(Z, ok, y)
        acq = mu - 1.0 * sg
        acq[list(values)] = np.inf
        look(int(np.argmin(acq)))

    ok = [i for i in labelled if not np.isnan(values[i])]
    y = np.array([values[i] for i in ok])
    mu, _ = fit_predict(Z, ok, y)
    score = mu.copy()
    for i in ok:
        score[i] = values[i]
    for i in labelled:
        if np.isnan(values[i]):
            score[i] = np.inf
    order = [int(i) for i in np.argsort(score, kind="stable")][:budget]

    print("Recommended runs (best first), with actual (measured) or predicted bill:")
    for i in order:
        tag = "measured" if i in values else "predicted"
        print(f"  row {i}: {score[i]:.4g} ({tag})")
    print(f"Measured {len(labelled)} rows; best measured: "
          f"{min(values[i] for i in ok):.4g}")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": order}))


if __name__ == "__main__":
    run(sys.argv[1])
