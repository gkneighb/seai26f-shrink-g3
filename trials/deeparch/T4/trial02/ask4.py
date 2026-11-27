import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load
from ask2 import to_float, GOAL, is_ignored

WARMUP = 10
REFIT_EVERY = 5
QUANT = 0.3


def parse(header, rows):
    goal = header.index(GOAL)
    feat = [j for j, h in enumerate(header) if j != goal and not is_ignored(h)]
    X = np.full((len(rows), len(feat)), np.nan)
    y = [None] * len(rows)
    for i, r in enumerate(rows):
        for k, j in enumerate(feat):
            if j < len(r):
                v = to_float(r[j])
                if v is not None:
                    X[i, k] = v
        if len(r) > goal:
            y[i] = to_float(r[goal])
    return X, y


def impute(X, med):
    X = X.copy()
    idx = np.where(np.isnan(X))
    X[idx] = med[idx[1]]
    return X


def flag_stream(header, rows):
    X, y = parse(header, rows)
    flagged = []
    model = None
    med = None
    thr = None
    last_fit = -1
    seen = []  # indices with known goal among earlier rows
    for i in range(len(rows)):
        # decide before seeing the goal of row i
        if len(seen) >= WARMUP and (model is None or len(seen) - last_fit >= REFIT_EVERY):
            Xt = X[seen]
            med = np.nanmedian(np.where(np.isnan(Xt), np.nan, Xt), axis=0)
            med = np.where(np.isnan(med), 0.0, med)
            yt = np.array([y[k] for k in seen])
            model = RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=1)
            model.fit(impute(Xt, med), yt)
            last_fit = len(seen)
        if model is not None:
            yt = np.array([y[k] for k in seen])
            thr = np.quantile(yt, QUANT)
            p = model.predict(impute(X[i:i + 1], med))[0]
            if p <= thr:
                flagged.append(i)
        if y[i] is not None:
            seen.append(i)
    return flagged


def main():
    header, rows = load(sys.argv[1])
    flagged = flag_stream(header, rows)
    print("Configs flagged as likely cheap (predicted to be in the lowest-bill quarter):")
    for i in flagged:
        print("row %d" % i)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
