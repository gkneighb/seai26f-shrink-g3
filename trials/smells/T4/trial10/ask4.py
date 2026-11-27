import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load
from ask2 import build

HEUR = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method",
        "ATFD_method", "FDP_method", "CINT_method", "FANOUT_method", "CC_method"]


def heuristic(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    n = len(rows)
    h = np.zeros(n)
    for name in HEUR:
        if name not in idx:
            continue
        v = np.array([float(r[idx[name]]) if idx[name] < len(r) and
                      r[idx[name]].strip() not in ("", "?") else 0.0
                      for r in rows], dtype=float)
        h += np.log1p(np.clip(v, 0, None))
    return h


def run(path, warm=30, step=10, frac=0.25):
    header, rows = load(path)
    X, Y, _ = build(header, rows)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    target = np.nansum(np.where(np.isnan(Y), 0.0, Y), axis=1) if Y.shape[1] else np.zeros(len(rows))
    heur = heuristic(header, rows)
    n = len(rows)
    flagged = []
    model = None
    thr = None
    last_fit = 0
    for i in range(n):
        if i >= warm and (model is None or i - last_fit >= step):
            yt = target[:i]
            if len(set(yt.tolist())) >= 2:
                m = RandomForestRegressor(n_estimators=200, random_state=0, min_samples_leaf=2,
                                          oob_score=True, n_jobs=1)
                m.fit(X[:i], yt)
                oob = np.nan_to_num(m.oob_prediction_, nan=0.0)
                model = m
                thr = np.quantile(oob, 1 - frac)
                last_fit = i
        flag = False
        if model is not None:
            p = model.predict(X[i:i + 1])[0]
            flag = p >= thr and p > 0
        elif i >= 4:
            t = np.quantile(heur[:i], 1 - frac)
            flag = heur[i] >= t
        if flag:
            flagged.append(i)
    return flagged


def main():
    flagged = run(sys.argv[1])
    print(f"Flagged {len(flagged)} methods as likely worst offenders on arrival: {flagged}")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
