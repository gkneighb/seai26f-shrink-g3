import sys, json
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from ask1 import load, goal_indices
from ask2 import feature_columns, build_features, to_float

WARMUP = 12
QUANT = 0.3


def goal_vals(r, gi):
    out = []
    for i in gi:
        v = to_float(r[i]) if i < len(r) else None
        if v is None:
            return None
        out.append(v)
    return out


def scores_of(G):
    G = np.array(G, dtype=float)
    lo, hi = G.min(0), G.max(0)
    span = np.where(hi > lo, hi - lo, 1.0)
    norm = (G - lo) / span
    return np.sqrt((norm ** 2).mean(1))


def run(path):
    header, rows = load(path)
    gi = goal_indices(header)
    cols = feature_columns(header, gi)
    known = {}
    flagged = []
    model = None
    mdim = None
    thr = None
    last_fit = -100
    for n, r in enumerate(rows):
        train = sorted(known)
        if len(train) >= WARMUP:
            X = build_features(header, rows[:n + 1], cols)
            refit = (model is None or X.shape[1] != mdim or
                     n - last_fit >= (1 if n < 300 else 10))
            if refit:
                s = scores_of([known[t] for t in train])
                thr = float(np.quantile(s, QUANT))
                model = RandomForestRegressor(n_estimators=60, random_state=1,
                                              min_samples_leaf=2, n_jobs=1)
                model.fit(X[train], s)
                mdim = X.shape[1]
                last_fit = n
            p = float(model.predict(X[n:n + 1])[0])
            if p <= thr:
                flagged.append(n)
        g = goal_vals(r, gi)
        if g is not None:
            known[n] = g
    return flagged, len(rows)


def main():
    path = sys.argv[1]
    flagged, total = run(path)
    print(f"Processed {total} arriving plans in file order; first {WARMUP} known plans used as warm-up.")
    print("Flagged as likely top-quarter (predicted before seeing goals):")
    print(", ".join(str(x) for x in flagged) if flagged else "none")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
