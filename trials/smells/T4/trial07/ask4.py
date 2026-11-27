import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load, to_num
from ask2 import GOALS, feature_names, build_matrix, has_known


def stream_flags(header, rows, warmup=8, refit_every=5):
    idx = {h: i for i, h in enumerate(header)}
    goals = [g for g in GOALS if g in idx]
    feats = feature_names(header)
    X = build_matrix(header, rows, feats)
    score = np.array([sum(1.0 if to_num(r[idx[g]]) > 0 else 0.0 for g in goals)
                      if has_known(r, idx, goals) else np.nan for r in rows])
    loc_i = feats.index("LOC_method") if "LOC_method" in feats else None
    flagged = []
    model = None
    thr = None
    last_fit = -1
    for i in range(len(rows)):
        known = [j for j in range(i) if not np.isnan(score[j])]
        decision = False
        if len(known) >= warmup and len(set(score[known].tolist())) > 1:
            if model is None or i - last_fit >= refit_every:
                model = RandomForestRegressor(n_estimators=100, random_state=0,
                                              min_samples_leaf=2, oob_score=True,
                                              n_jobs=-1)
                model.fit(X[known], score[known])
                oob = np.nan_to_num(model.oob_prediction_)
                thr = float(np.percentile(oob, 75))
                last_fit = i
            p = float(model.predict(X[i:i + 1])[0])
            decision = p >= thr and p > 0
        elif loc_i is not None and len(known) >= 4:
            vals = X[known, loc_i]
            decision = X[i, loc_i] >= np.percentile(vals, 75) and X[i, loc_i] > 0
        if decision:
            flagged.append(i)
    return flagged


def main():
    path = sys.argv[1]
    header, rows = load(path)
    flagged = stream_flags(header, rows)
    print(f"Flagged {len(flagged)} of {len(rows)} arriving methods as likely worst offenders "
          f"(predicted top quarter by Is_LM+ / Is_FE+), using only earlier rows:")
    for i in flagged:
        print(f"row {i}")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
