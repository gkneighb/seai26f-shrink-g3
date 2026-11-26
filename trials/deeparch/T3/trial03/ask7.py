import sys
import csv
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

GOAL = "Aws-theano-"
BUDGET = 12


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def feature_matrix(header, rows):
    cols = []
    for j, name in enumerate(header):
        if name == GOAL or name.endswith("X") or name.endswith("+") or name.endswith("-"):
            continue
        raw = [r[j].strip() if j < len(r) else "?" for r in rows]
        vals = []
        ok = True
        for v in raw:
            if v == "?" or v == "":
                vals.append(None)
                continue
            try:
                vals.append(float(v))
            except ValueError:
                ok = False
                break
        if not ok:
            cats = {}
            vals = []
            for v in raw:
                if v in ("?", ""):
                    vals.append(None)
                else:
                    vals.append(float(cats.setdefault(v, len(cats))))
        present = [v for v in vals if v is not None]
        med = float(np.median(present)) if present else 0.0
        arr = np.array([med if v is None else v for v in vals], dtype=float)
        sd = arr.std()
        arr = (arr - arr.mean()) / (sd if sd > 0 else 1.0)
        cols.append(arr)
    return np.column_stack(cols) if cols else np.zeros((len(rows), 1))


def main():
    path = sys.argv[1]
    header, rows = load(path)
    gi = header.index(GOAL)
    X = feature_matrix(header, rows)

    if len(sys.argv) > 2:
        cand = [int(a) for a in sys.argv[2:] if 0 <= int(a) < len(rows)]
    else:
        cand = list(range(len(rows)))

    labelled = []
    values = {}

    def look(i):
        # the only place goals are read
        labelled.append(i)
        try:
            values[i] = float(rows[i][gi])
        except (ValueError, IndexError):
            values[i] = None

    # initial design: farthest-point sampling from the point nearest the centre
    n_init = min(5, BUDGET, len(cand))
    Xc = X[cand]
    centre = Xc.mean(axis=0)
    first = cand[int(np.argmin(((Xc - centre) ** 2).sum(axis=1)))]
    look(first)
    while len(labelled) < n_init:
        d = np.min(((X[cand][:, None, :] - X[labelled][None, :, :]) ** 2).sum(axis=2), axis=1)
        for i, c in enumerate(cand):
            if c in labelled:
                d[i] = -1
        look(cand[int(np.argmax(d))])

    # model-guided selection
    while len(labelled) < min(BUDGET, len(cand)):
        good = [i for i in labelled if values[i] is not None]
        rest = [c for c in cand if c not in labelled]
        if not rest:
            break
        if len(good) < 3:
            look(rest[0])
            continue
        y = np.log(np.maximum(np.array([values[i] for i in good]), 1e-12))
        rf = RandomForestRegressor(n_estimators=200, random_state=0, min_samples_leaf=1)
        rf.fit(X[good], y)
        per = np.array([t.predict(X[rest]) for t in rf.estimators_])
        score = per.mean(axis=0) - 1.0 * per.std(axis=0)
        look(rest[int(np.argmin(score))])

    known = sorted([i for i in labelled if values[i] is not None], key=lambda i: values[i])
    picks = known[:BUDGET]

    print("Twelve runs to train (cheapest observed first):")
    for i in picks:
        print(f"  row {i}: bill {values[i]}  config {dict(zip(header[:-1], rows[i][:-1]))}")
    if picks:
        print(f"Cheapest setup found: row {picks[0]} with bill {values[picks[0]]}")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
