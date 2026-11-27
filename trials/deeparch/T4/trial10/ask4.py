import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load
from ask2 import build_features, to_float, GOAL


def flag_stream(header, rows, warmup=12, refit_every=8):
    g = header.index(GOAL)
    feat_idx = [j for j, h in enumerate(header)
                if j != g and not h.endswith("X")]
    ys = [to_float(r[g]) if len(r) > g else None for r in rows]
    flagged = []
    model = None
    last_fit = -10**9
    for i in range(len(rows)):
        known = [k for k in range(i) if ys[k] is not None]
        if len(known) < warmup:
            continue
        # only rows up to and including i are used for features
        X = build_features(header, rows[:i + 1], feat_idx)
        if model is None or i - last_fit >= refit_every:
            model = RandomForestRegressor(n_estimators=100, random_state=0,
                                          n_jobs=-1)
            model.fit(X[known], np.array([ys[k] for k in known]))
            last_fit = i
        pred = float(model.predict(X[i:i + 1])[0])
        thr = float(np.percentile([ys[k] for k in known], 25))
        if pred <= thr:
            flagged.append(i)
    return flagged


def main():
    path = sys.argv[1]
    header, rows = load(path)
    flagged = flag_stream(header, rows)
    print("Rows flagged as likely cheap (predicted best quarter) as they arrived:")
    print(flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
