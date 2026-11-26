import sys, json
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from ask1 import load, goal_indices
from ask2 import feature_columns, build_features, to_float

BUDGET = 12
INIT = 6


def look(rows, gi, n):
    """Pay to look at the goals of row n."""
    out = []
    for i in gi:
        v = to_float(rows[n][i]) if i < len(rows[n]) else None
        if v is None:
            return None
        out.append(v)
    return out


def zscores(known):
    G = np.log1p(np.maximum(np.array(list(known.values()), dtype=float), 0))
    mu, sd = G.mean(0), G.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    return mu, sd


def score_of(v, mu, sd):
    z = (np.log1p(max_pos(v)) - mu) / sd
    return float(z.mean())


def max_pos(v):
    return np.maximum(np.array(v, dtype=float), 0)


def fit_predict(X, known, pool):
    mu, sd = zscores(known)
    ids = list(known)
    y = np.array([score_of(known[n], mu, sd) for n in ids])
    m = RandomForestRegressor(n_estimators=300, random_state=1, min_samples_leaf=1)
    m.fit(X[ids], y)
    return m.predict(X[pool]), mu, sd


def choose(path, subset=None):
    header, rows = load(path)
    gi = goal_indices(header)
    cols = feature_columns(header, gi)
    X = build_features(header, rows, cols)
    pool_all = [n for n in range(len(rows)) if subset is None or n in subset]
    if not pool_all:
        return [], [], {}
    Xs = X.copy()
    sd = Xs.std(0)
    sd[sd == 0] = 1.0
    Xs = (Xs - Xs.mean(0)) / sd

    labelled = []
    known = {}

    def label(n):
        labelled.append(n)
        g = look(rows, gi, n)
        if g is not None:
            known[n] = g

    # diverse start: farthest-point sampling
    P = Xs[pool_all]
    start = int(np.argmin(((P - P.mean(0)) ** 2).sum(1)))
    chosen = [start]
    d = ((P - P[start]) ** 2).sum(1)
    while len(chosen) < min(INIT, len(pool_all)):
        j = int(np.argmax(d))
        chosen.append(j)
        d = np.minimum(d, ((P - P[j]) ** 2).sum(1))
    for j in chosen:
        label(pool_all[j])

    # greedy exploitation
    while len(labelled) < min(BUDGET, len(pool_all)):
        rest = [n for n in pool_all if n not in labelled]
        if len(known) < 2:
            label(rest[0])
            continue
        pred, _, _ = fit_predict(X, known, rest)
        label(rest[int(np.argmin(pred))])

    # final ranking
    if len(known) >= 2:
        rest = [n for n in pool_all if n not in known]
        pred, mu, sdv = fit_predict(X, known, rest) if rest else (np.array([]), *zscores(known))
        sc = {n: score_of(known[n], mu, sdv) for n in known}
        for n, p in zip(rest, pred):
            sc[n] = float(p)
    else:
        sc = {n: 0.0 for n in pool_all}
    picks = sorted(sc, key=lambda n: sc[n])[:12]
    return labelled, picks, sc


def main():
    path = sys.argv[1]
    subset = set(int(x) for x in sys.argv[2:]) or None
    labelled, picks, sc = choose(path, subset)
    print("Send these plans for full review (best first), chosen with a model trained on "
          f"only {len(labelled)} looked-at plans:")
    for n in picks:
        tag = "checked" if n in labelled else "predicted"
        print(f"row {n}: score={sc[n]:.3f} ({tag})")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
