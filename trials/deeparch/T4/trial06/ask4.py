import json
import sys

import numpy as np

from ask1 import load, to_float
from ask2 import fill


def run(path, subset=None):
    header, rows = load(path)
    goal_idx = header.index("Aws-theano-")
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feat = [j for j in range(len(header)) if j != goal_idx and j not in ignore]
    nf = len(feat)

    X, y = [], []
    flagged = []
    model = None
    med = None
    last_fit = 0
    warm = 10
    seen = 0

    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        x = [to_float(r[j]) if j < len(r) else None for j in feat]
        g = to_float(r[goal_idx]) if goal_idx < len(r) else None
        seen += 1

        # decide before seeing the goal
        if len(y) >= warm:
            if model is None or len(y) - last_fit >= max(3, len(y) // 20):
                from sklearn.ensemble import RandomForestRegressor
                med = []
                for j in range(nf):
                    col = [q[j] for q in X if q[j] is not None]
                    med.append(float(np.median(col)) if col else 0.0)
                model = RandomForestRegressor(n_estimators=100, random_state=0,
                                              min_samples_leaf=2, n_jobs=1)
                model.fit(fill(X, med), np.array(y, dtype=float))
                last_fit = len(y)
            pred = float(model.predict(fill([x], med))[0])
            thr = float(np.quantile(np.array(y, dtype=float), 0.25))
            if pred <= thr:
                flagged.append(i)

        # now the goal is revealed
        if g is not None:
            X.append(x)
            y.append(g)

    print(f"Processed {seen} arriving configs in order; "
          f"flagged {len(flagged)} as likely to be in the cheapest quarter.")
    print("Method: random forest trained on earlier runs only; a row is flagged when "
          "its predicted bill is at or below the 25th percentile of earlier bills "
          f"(no flags during the first {warm} labelled rows).")
    if flagged:
        print("Flagged rows: " + ", ".join(map(str, flagged)))
    print("RESULT " + json.dumps({"flagged": flagged}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass
    run(sys.argv[1], subset)


if __name__ == "__main__":
    main()
