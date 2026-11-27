import sys
import json

import numpy as np

from ask1 import load, score_rows
from ask2 import feature_columns, build_features
from ask1 import goal_columns, to_num

WARMUP = 12
RETRAIN = 10
QUANT = 0.25


def has_goals(row, gi):
    return any(i < len(row) and to_num(row[i]) is not None for i in gi)


def run(header, data):
    from sklearn.ensemble import RandomForestRegressor
    gi = [i for i, _ in goal_columns(header)]
    cols = feature_columns(header)
    flagged = []
    seen = []  # indices of arrived rows with known goals
    model = None
    thresh = None
    last_train = -10**9
    for i in range(len(data)):
        flag = False
        if len(seen) >= WARMUP:
            X = build_features(header, data[:i + 1], cols)
            if model is None or len(seen) - last_train >= RETRAIN:
                scores, _, _ = score_rows(header, data, seen)
                y = np.array([scores[r] for r in seen])
                thresh = float(np.quantile(y, QUANT))
                model = RandomForestRegressor(n_estimators=60, random_state=0, n_jobs=1)
                model.fit(X[seen], y)
                last_train = len(seen)
            pred = float(model.predict(X[i:i + 1])[0])
            flag = pred <= thresh
        if flag:
            flagged.append(i)
        if has_goals(data[i], gi):
            seen.append(i)
    return flagged


def main():
    header, data = load(sys.argv[1])
    flagged = run(header, data)
    print(f"Flagged {len(flagged)} of {len(data)} arriving plans as likely top-quarter "
          f"(decided on arrival, using only earlier plans):")
    print("Rows: " + ", ".join(map(str, flagged)))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
