import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load, to_num
from ask2 import feature_matrix

MIN_HIST = 20
REFIT_EVERY = 10


def goal_cols(header):
    return [i for i, h in enumerate(header)
            if (h.endswith("-") or h.endswith("+")) and not h.endswith("X")]


def scores(header, goals, G):
    G = np.asarray(G, float)
    lo = G.min(axis=0)
    hi = G.max(axis=0)
    rng = np.where(hi - lo == 0, 1.0, hi - lo)
    Z = (G - lo) / rng
    for k, i in enumerate(goals):
        if header[i].endswith("+"):
            Z[:, k] = 1 - Z[:, k]
    return (Z ** 2).mean(axis=1)


def run(path, subset=None):
    header, data = load(path)
    goals = goal_cols(header)
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X")]
    hist_idx, hist_goals = [], []
    flagged = []
    model = None
    last_fit = -10**9
    thresh = None
    for n, r in enumerate(data):
        if subset is not None and n not in subset:
            continue
        # decide before seeing goals
        if len(hist_idx) >= MIN_HIST:
            X = feature_matrix(header, data[:n + 1], feats)
            if model is None or len(hist_idx) - last_fit >= REFIT_EVERY:
                s = scores(header, goals, hist_goals)
                thresh = float(np.quantile(s, 0.25))
                model = RandomForestRegressor(n_estimators=100, random_state=1,
                                              min_samples_leaf=2, n_jobs=-1)
                model.fit(X[hist_idx], s)
                last_fit = len(hist_idx)
            pred = float(model.predict(X[n:n + 1])[0])
            if pred <= thresh:
                flagged.append(n)
        # now the goals are revealed
        vals = [to_num(r[i]) if i < len(r) else None for i in goals]
        if all(v is not None for v in vals):
            hist_idx.append(n)
            hist_goals.append(vals)
    return flagged, len(hist_idx)


def main():
    path = sys.argv[1]
    subset = None
    if len(sys.argv) > 2:
        try:
            subset = set(int(a.strip(",[]")) for a in sys.argv[2:] if a.strip(",[]"))
        except ValueError:
            subset = None
    flagged, nh = run(path, subset)
    print(f"Plans flagged as likely top-quarter on arrival (needs {MIN_HIST} costed plans first): {len(flagged)}")
    print("Rows: " + ", ".join(str(n) for n in flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
