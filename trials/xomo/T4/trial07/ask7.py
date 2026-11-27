import json
import sys

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor

from ask1 import load, goal_indices, to_float
from ask2 import build_features

BUDGET = 12
INIT = 5


def prepare(header, data):
    X = build_features(header, data)
    med = np.nanmedian(np.where(np.isnan(X), np.nan, X), axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    X = np.where(np.isnan(X), med, X)
    sd = X.std(axis=0)
    keep = sd > 0
    X = (X[:, keep] - X[:, keep].mean(axis=0)) / sd[keep]
    return X


def look(data, gi, n):
    r = data[n]
    v = [to_float(r[i]) if i < len(r) else None for i in gi]
    return v if all(x is not None for x in v) else None


def scores_of(labels):
    ok = {n: v for n, v in labels.items() if v is not None}
    if not ok:
        return {}
    k = len(next(iter(ok.values())))
    lo = [min(v[j] for v in ok.values()) for j in range(k)]
    hi = [max(v[j] for v in ok.values()) for j in range(k)]
    out = {}
    for n, v in ok.items():
        norm = [(v[j] - lo[j]) / (hi[j] - lo[j]) if hi[j] > lo[j] else 0.0 for j in range(k)]
        out[n] = (sum(x * x for x in norm) / k) ** 0.5
    return out


def choose(path):
    header, data = load(path)
    gi = goal_indices(header)
    N = len(data)
    X = prepare(header, data)
    labels = {}
    k = min(INIT, N)
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    for c in range(k):
        idx = np.where(km.labels_ == c)[0]
        d = ((X[idx] - km.cluster_centers_[c]) ** 2).sum(axis=1)
        labels[int(idx[np.argmin(d)])] = None
    for n in list(labels):
        labels[n] = look(data, gi, n)
    while len(labels) < min(BUDGET, N):
        sc = scores_of(labels)
        rest = [n for n in range(N) if n not in labels]
        if len(sc) < 3:
            n = rest[0]
        else:
            tr = sorted(sc)
            y = np.array([sc[t] for t in tr])
            m = RandomForestRegressor(n_estimators=200, random_state=1, min_samples_leaf=1)
            m.fit(X[tr], y)
            per = np.array([t.predict(X[rest]) for t in m.estimators_])
            acq = per.mean(axis=0) - 0.5 * per.std(axis=0)
            n = rest[int(np.argmin(acq))]
        labels[n] = look(data, gi, n)
    return header, gi, labels


def main():
    header, gi, labels = choose(sys.argv[1])
    sc = scores_of(labels)
    picks = sorted(sc, key=lambda n: (sc[n], n))
    print("Send these rows for full review (chosen by sequential model-guided search; "
          "only these rows' goals were examined):")
    for n in picks:
        g = ", ".join(f"{header[i]}={labels[n][j]:g}" for j, i in enumerate(gi))
        print(f"row {n}: score={sc[n]:.4f}  {g}")
    print(f"Best among them: row {picks[0]}" if picks else "No scorable rows found.")
    print("RESULT " + json.dumps({"labelled": sorted(labels), "picks": picks}))


if __name__ == "__main__":
    main()
