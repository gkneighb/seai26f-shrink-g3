import sys
import csv
import json
import numpy as np
from sklearn.ensemble import RandomForestRegressor

GOAL = "Aws-theano-"
BUDGET = 12


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    gi = header.index(GOAL)
    feat_idx = [i for i, h in enumerate(header) if i != gi and not h.endswith("X")]

    def num(s):
        try:
            return float(s)
        except ValueError:
            return np.nan

    X = np.array([[num(row[i]) for i in feat_idx] for row in rows], float)
    goals = [num(row[gi]) for row in rows]
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    idx = np.where(np.isnan(X))
    X[idx] = med[idx[1]]
    return header, X, goals


def run(path):
    header, X, goals = load(path)
    n = len(X)
    budget = min(BUDGET, n)
    labelled = []
    values = {}

    def look(i):
        # the only place goal values are accessed
        labelled.append(i)
        values[i] = goals[i]

    sd = X.std(axis=0)
    sd[sd == 0] = 1
    Z = (X - X.mean(axis=0)) / sd
    rng = np.random.RandomState(0)

    # initial diverse design: farthest-point sampling
    first = int(rng.randint(n))
    look(first)
    d = np.linalg.norm(Z - Z[first], axis=1)
    n_init = min(5, budget)
    while len(labelled) < n_init:
        j = int(np.argmax(d))
        look(j)
        d = np.minimum(d, np.linalg.norm(Z - Z[j], axis=1))

    # sequential model-guided selection
    while len(labelled) < budget:
        ok = [i for i in labelled if not np.isnan(values[i])]
        rest = np.array([i for i in range(n) if i not in values])
        if len(rest) == 0:
            break
        if len(ok) < 3:
            j = int(rest[rng.randint(len(rest))])
            look(j)
            continue
        y = np.log(np.maximum([values[i] for i in ok], 1e-9))
        m = RandomForestRegressor(n_estimators=200, random_state=0, min_samples_leaf=1)
        m.fit(Z[ok], y)
        preds = np.array([t.predict(Z[rest]) for t in m.estimators_])
        score = preds.mean(axis=0) - 1.0 * preds.std(axis=0)
        look(int(rest[np.argmin(score)]))

    ok = [i for i in labelled if not np.isnan(values[i])]
    picks = sorted(ok, key=lambda i: values[i])
    print("Rows evaluated (run) and their bills, cheapest first:")
    for i in picks:
        print(f"  row {i}: {values[i]}")
    if picks:
        print(f"Cheapest setup found: row {picks[0]} with bill {values[picks[0]]}")
        print("Config:", dict(zip([h for h in header if h != GOAL and not h.endswith('X')], X[picks[0]].tolist())))
    print("RESULT " + json.dumps({"labelled": [int(i) for i in labelled],
                                  "picks": [int(i) for i in picks]}))


if __name__ == "__main__":
    run(sys.argv[1])
