import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load, goal_indices, to_float
from ask2 import feature_indices, build_features

BUDGET = 12
SEEDS = 5


def look(header, rows, gi, n):
    """The only place goals are read: costs one label."""
    g = [to_float(rows[n][i]) if i < len(rows[n]) else None for i in gi]
    return g if all(v is not None for v in g) else None


def scores_of(header, gi, labelled):
    ok = [n for n, g in labelled.items() if g is not None]
    if not ok:
        return {}
    G = np.array([labelled[n] for n in ok], dtype=float)
    lo, hi = G.min(axis=0), G.max(axis=0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    Z = (G - lo) / span
    for k, i in enumerate(gi):
        if header[i].endswith("+"):
            Z[:, k] = 1 - Z[:, k]
    d = np.sqrt((Z ** 2).mean(axis=1))
    return {n: float(v) for n, v in zip(ok, d)}


def choose(header, rows):
    gi = goal_indices(header)
    fi = feature_indices(header, gi)
    X = build_features(header, rows, fi)
    N = len(rows)
    if N == 0:
        return {}, [], gi
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - X.mean(axis=0)) / sd

    labelled = {}
    # diverse seeds: farthest-first from the row nearest the centre
    first = int(np.argmin(((Z) ** 2).sum(axis=1)))
    chosen = [first]
    mind = ((Z - Z[first]) ** 2).sum(axis=1)
    while len(chosen) < min(SEEDS, N, BUDGET):
        nxt = int(np.argmax(mind))
        chosen.append(nxt)
        mind = np.minimum(mind, ((Z - Z[nxt]) ** 2).sum(axis=1))
    for n in chosen:
        labelled[n] = look(header, rows, gi, n)

    while len(labelled) < min(BUDGET, N):
        sc = scores_of(header, gi, labelled)
        cand = [n for n in range(N) if n not in labelled]
        if len(sc) >= 3 and cand:
            ids = list(sc)
            y = np.array([sc[n] for n in ids])
            model = RandomForestRegressor(n_estimators=200, random_state=0,
                                          min_samples_leaf=1)
            model.fit(X[ids], y)
            per = np.array([t.predict(X[cand]) for t in model.estimators_])
            lcb = per.mean(axis=0) - 0.5 * per.std(axis=0)
            nxt = cand[int(np.argmin(lcb))]
        elif cand:
            nxt = cand[int(np.argmax(np.min(
                [((Z[cand] - Z[m]) ** 2).sum(axis=1) for m in labelled], axis=0)))]
        else:
            break
        labelled[nxt] = look(header, rows, gi, nxt)

    sc = scores_of(header, gi, labelled)
    picks = sorted(sc, key=lambda n: (sc[n], n))
    return labelled, picks, gi, sc


def main():
    path = sys.argv[1]
    header, rows = load(path)
    labelled, picks, gi, sc = choose(header, rows)
    print(f"Send these {len(picks)} plans for full cost review (best expected first). "
          f"Chosen by sequentially reviewing plans and steering a model "
          f"toward the best region; at most {BUDGET} plans were examined.")
    for n in picks:
        g = ", ".join(f"{header[i]}={labelled[n][k]:g}" for k, i in enumerate(gi))
        print(f"row {n}: distance={sc[n]:.4f}  {g}")
    print("RESULT " + json.dumps({"labelled": sorted(labelled), "picks": picks}))


if __name__ == "__main__":
    main()
