import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

from ask1 import load
from ask2 import GOAL
from ask4 import parse, impute


def strange(header, rows, k=5):
    X, y = parse(header, rows)
    known = [i for i in range(len(rows)) if y[i] is not None]
    if len(known) < 6:
        return [], {}
    Xk = X[known]
    med = np.nanmedian(Xk, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xi = impute(Xk, med)
    yk = np.array([y[i] for i in known])
    oof = np.zeros(len(known))
    kf = KFold(n_splits=min(10, len(known)), shuffle=True, random_state=0)
    for tr, te in kf.split(Xi):
        m = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=1)
        m.fit(Xi[tr], yk[tr])
        oof[te] = m.predict(Xi[te])
    res = np.abs(yk - oof)
    order = np.argsort(-res, kind="mergesort")
    top = [known[j] for j in order[:k]]
    info = {known[j]: (yk[j], oof[j]) for j in order[:k]}
    return top, info


def main():
    header, rows = load(sys.argv[1])
    top, info = strange(header, rows)
    print("Runs whose bill fits their settings worst (recorded vs. cross-validated model estimate):")
    for i in top:
        a, p = info[i]
        print("row %d: recorded bill %.4f, expected from settings %.4f" % (i, a, p))
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
