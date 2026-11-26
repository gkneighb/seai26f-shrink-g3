import sys
import json
import numpy as np
from ask1 import load
from ask2 import build_features, to_float


def goal_matrix(header, rows, goals):
    vals = []
    for r in rows:
        v = []
        for i, d in goals:
            x = to_float(r[i]) if i < len(r) else None
            v.append(x)
        vals.append(v)
    return vals


def scores_for(vals, goals, idx):
    """Normalised distance to ideal (0 best) using ranges of rows in idx."""
    arr = np.array([vals[k] for k in idx], dtype=float)
    lo = arr.min(axis=0)
    hi = arr.max(axis=0)
    span = np.where(hi - lo == 0, 1.0, hi - lo)
    z = (arr - lo) / span
    for j, (_, d) in enumerate(goals):
        if d == 1:
            z[:, j] = 1 - z[:, j]
    return np.sqrt((z ** 2).mean(axis=1))


def run(path):
    from sklearn.ensemble import RandomForestRegressor
    header, rows = load(path)
    goals = []
    for i, h in enumerate(header):
        if h.endswith("-") or h.endswith("+"):
            goals.append((i, -1 if h.endswith("-") else 1))
    gset = {i for i, _ in goals}
    feat_idx = [i for i, h in enumerate(header)
                if i not in gset and not h.endswith("X")]
    vals = goal_matrix(header, rows, goals)
    complete = [all(x is not None for x in v) for v in vals]

    flagged = []
    warmup = 12
    for n in range(len(rows)):
        prior = [k for k in range(n) if complete[k]]
        if len(prior) < warmup:
            continue
        X = build_features(header, rows[:n + 1], feat_idx)
        y = scores_for(vals, goals, prior)
        model = RandomForestRegressor(n_estimators=40, random_state=1,
                                      min_samples_leaf=1, n_jobs=-1)
        model.fit(X[prior], y)
        pred = float(model.predict(X[[n]])[0])
        cut = float(np.quantile(y, 0.25))
        if pred <= cut:
            flagged.append(n)

    print(f"Processed {len(rows)} plans in arrival order.")
    print(f"Flagged {len(flagged)} plans as likely top-quarter "
          f"(predicted from earlier plans only; first {warmup} are warm-up).")
    print("Flagged rows: " + ", ".join(map(str, flagged)))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
