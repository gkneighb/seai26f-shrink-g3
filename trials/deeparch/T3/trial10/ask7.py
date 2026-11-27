import sys
import csv
import json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    gi = header.index("Aws-theano-")
    feat_idx = [i for i, h in enumerate(header) if i != gi]
    X = np.full((len(rows), len(feat_idx)), np.nan)
    for r, row in enumerate(rows):
        for c, i in enumerate(feat_idx):
            try:
                X[r, c] = float(row[i])
            except (ValueError, IndexError):
                pass
    raw_goal = [row[gi] if gi < len(row) else "?" for row in rows]
    return header, [header[i] for i in feat_idx], X, raw_goal


class Oracle:
    def __init__(self, raw, limit=12):
        self.raw = raw
        self.limit = limit
        self.seen = {}

    def look(self, i):
        if i in self.seen:
            return self.seen[i]
        if len(self.seen) >= self.limit:
            raise RuntimeError("budget exhausted")
        try:
            v = float(self.raw[i])
        except ValueError:
            v = float("nan")
        self.seen[i] = v
        return v


def prepare(X):
    X = X.copy()
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    idx = np.where(np.isnan(X))
    X[idx] = med[idx[1]]
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return (X - X.mean(axis=0)) / sd


def initial_points(Z, k):
    c = Z.mean(axis=0)
    first = int(np.argmin(((Z - c) ** 2).sum(axis=1)))
    chosen = [first]
    d = ((Z - Z[first]) ** 2).sum(axis=1)
    while len(chosen) < k:
        j = int(np.argmax(d))
        chosen.append(j)
        d = np.minimum(d, ((Z - Z[j]) ** 2).sum(axis=1))
    return chosen


def fit_predict(Z, idxs, ys):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
    y = np.log(np.maximum(np.array(ys), 1e-9))
    kern = ConstantKernel(1.0) * Matern(length_scale=np.ones(Z.shape[1]) * 3.0,
                                        length_scale_bounds=(0.1, 100.0), nu=2.5) \
        + WhiteKernel(0.1, (1e-6, 1.0))
    gp = GaussianProcessRegressor(kernel=kern, normalize_y=True,
                                  n_restarts_optimizer=2, random_state=0)
    gp.fit(Z[idxs], y)
    mu, sd = gp.predict(Z, return_std=True)
    return mu, sd


def main(path):
    header, names, X, raw = load(path)
    n = len(X)
    Z = prepare(X)
    oracle = Oracle(raw, 12)
    budget = min(12, n)

    valid = [i for i in range(n) if raw[i].strip() not in ("?", "")]
    order = initial_points(Z, min(5, budget))
    for i in order:
        if i in valid:
            oracle.look(i)
    while len(oracle.seen) < min(5, len(valid)):
        extra = [j for j in valid if j not in oracle.seen]
        oracle.look(extra[0])

    while len(oracle.seen) < min(budget, len(valid)):
        idxs = [i for i, v in oracle.seen.items() if not np.isnan(v)]
        ys = [oracle.seen[i] for i in idxs]
        try:
            mu, sd = fit_predict(Z, idxs, ys)
            score = mu - 1.0 * sd
        except Exception:
            score = np.random.RandomState(0).rand(n)
        score = np.array(score, dtype=float)
        for i in range(n):
            if i in oracle.seen or i not in set(valid):
                score[i] = np.inf
        oracle.look(int(np.argmin(score)))

    known = sorted([(v, i) for i, v in oracle.seen.items() if not np.isnan(v)])
    picks = [i for v, i in known][:12]

    if len(picks) < 12:
        idxs = [i for v, i in known]
        ys = [v for v, i in known]
        try:
            mu, _ = fit_predict(Z, idxs, ys)
            rest = [i for i in np.argsort(mu) if i not in oracle.seen]
            picks += [int(i) for i in rest[:12 - len(picks)]]
        except Exception:
            pass

    print("Rows whose bill was actually looked at (row: bill):")
    for v, i in known:
        print(f"  row {i}: {v}")
    if known:
        print(f"Cheapest observed setup: row {known[0][1]} with bill {known[0][0]}")
    print("Recommended twelve runs (best first):", picks)
    print("RESULT " + json.dumps({"labelled": sorted(int(i) for i in oracle.seen),
                                  "picks": [int(i) for i in picks]}))


if __name__ == "__main__":
    main(sys.argv[1])
