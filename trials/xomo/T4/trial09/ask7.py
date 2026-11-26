import sys
import json
import numpy as np
from ask1 import load
from ask2 import build_features, to_float

BUDGET = 12
INIT = 6


def score_rows(header, rows, goals, idx):
    """Normalised distance to ideal (0 best) using only the labelled rows idx."""
    arr = np.array([[to_float(rows[k][i]) if i < len(rows[k]) else None
                     for i, _ in goals] for k in idx], dtype=float)
    z = np.ones_like(arr)
    for j, (_, d) in enumerate(goals):
        col = arr[:, j]
        ok = ~np.isnan(col)
        if not ok.any():
            continue
        lo, hi = col[ok].min(), col[ok].max()
        span = (hi - lo) or 1.0
        v = (col - lo) / span
        if d == 1:
            v = 1 - v
        z[ok, j] = v[ok]
    return np.sqrt((z ** 2).mean(axis=1))


def run(path):
    from sklearn.ensemble import RandomForestRegressor
    header, rows = load(path)
    n = len(rows)
    goals = [(i, -1 if h.endswith("-") else 1) for i, h in enumerate(header)
             if h.endswith("-") or h.endswith("+")]
    gset = {i for i, _ in goals}
    feat_idx = [i for i, h in enumerate(header)
                if i not in gset and not h.endswith("X")]
    X = build_features(header, rows, feat_idx)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - X.mean(axis=0)) / sd

    labelled = []
    if n == 0:
        print("No plans.")
        print("RESULT " + json.dumps({"labelled": [], "picks": []}))
        return
    # diverse start: farthest-point sampling
    first = int(np.argmin(((Z) ** 2).sum(axis=1)))
    labelled.append(first)
    dist = ((Z - Z[first]) ** 2).sum(axis=1)
    while len(labelled) < min(INIT, n):
        k = int(np.argmax(dist))
        labelled.append(k)
        dist = np.minimum(dist, ((Z - Z[k]) ** 2).sum(axis=1))

    # active learning: label the most promising (with a little optimism)
    while len(labelled) < min(BUDGET, n):
        y = score_rows(header, rows, goals, labelled)
        model = RandomForestRegressor(n_estimators=150, random_state=1)
        model.fit(X[labelled], y)
        rest = [k for k in range(n) if k not in set(labelled)]
        per_tree = np.array([t.predict(X[rest]) for t in model.estimators_])
        acq = per_tree.mean(axis=0) - 0.5 * per_tree.std(axis=0)
        labelled.append(rest[int(np.argmin(acq))])

    y = score_rows(header, rows, goals, labelled)
    model = RandomForestRegressor(n_estimators=300, random_state=1)
    model.fit(X[labelled], y)
    pred = model.predict(X)
    final = {k: float(pred[k]) for k in range(n)}
    for k, s in zip(labelled, y):
        final[k] = float(s)
    picks = sorted(range(n), key=lambda k: final[k])[:BUDGET]

    print(f"Looked at the goals of {len(labelled)} plans, then ranked all {n} plans.")
    print("Recommended plans for full review (best first, score 0 is ideal):")
    for k in picks:
        tag = "measured" if k in set(labelled) else "predicted"
        print(f"  row {k}: {final[k]:.3f} ({tag})")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    run(sys.argv[1])
