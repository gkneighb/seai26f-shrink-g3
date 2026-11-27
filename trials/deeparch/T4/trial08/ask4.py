import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load
from ask2 import parse_float

GOAL = "Aws-theano-"
MIN_TRAIN = 10
REFIT_EVERY = 5


def raw_matrix(header, rows, feat_idx):
    X = np.full((len(rows), len(feat_idx)), np.nan)
    for i, r in enumerate(rows):
        for k, j in enumerate(feat_idx):
            if j < len(r):
                v = parse_float(r[j])
                if v is not None:
                    X[i, k] = v
    return X


def fill(X, med):
    X = X.copy()
    idx = np.where(np.isnan(X))
    X[idx] = med[idx[1]]
    return X


def flag_rows(path):
    header, rows = load(path)
    gi = header.index(GOAL)
    feat_idx = [j for j, h in enumerate(header)
                if j != gi and not h.endswith("X")]
    X = raw_matrix(header, rows, feat_idx)
    seen_idx = []
    seen_y = []
    flagged = []
    model = None
    med = None
    last_fit = 0
    for i, r in enumerate(rows):
        n = len(seen_y)
        if n >= MIN_TRAIN:
            if model is None or n - last_fit >= REFIT_EVERY:
                Xs = X[seen_idx]
                with np.errstate(all="ignore"):
                    med = np.nanmedian(Xs, axis=0)
                med = np.where(np.isnan(med), 0.0, med)
                model = RandomForestRegressor(
                    n_estimators=100, random_state=0, n_jobs=1
                ).fit(fill(Xs, med), np.array(seen_y))
                last_fit = n
            pred = model.predict(fill(X[i:i + 1], med))[0]
            thr = np.percentile(seen_y, 25)
            if pred <= thr:
                flagged.append(i)
        # now the goal becomes known
        y = parse_float(r[gi]) if gi < len(r) else None
        if y is not None:
            seen_idx.append(i)
            seen_y.append(y)
    return flagged


def main():
    path = sys.argv[1]
    flagged = flag_rows(path)
    print("Configs flagged as likely cheap (predicted in best quarter of bills):")
    for i in flagged:
        print(f"row {i}")
    print(f"Total flagged: {len(flagged)}")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
