import sys
import csv
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def to_float(v):
    try:
        return float(v)
    except Exception:
        return None


def build(header, rows):
    xs_idx, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h[-1] in "+-":
            goals.append((i, 1.0 if h[-1] == "+" else -1.0))
        else:
            xs_idx.append(i)
    X = np.full((len(rows), len(xs_idx)), np.nan)
    cats = {}
    for j, c in enumerate(xs_idx):
        for r, row in enumerate(rows):
            v = row[c].strip() if c < len(row) else "?"
            if v == "?" or v == "":
                continue
            f = to_float(v)
            if f is None:
                m = cats.setdefault(c, {})
                f = float(m.setdefault(v, len(m)))
            X[r, j] = f
    G = np.full((len(rows), len(goals)), np.nan)
    for j, (c, s) in enumerate(goals):
        for r, row in enumerate(rows):
            f = to_float(row[c]) if c < len(row) else None
            if f is not None:
                G[r, j] = -f * s * -1.0 if False else f * (-s)  # lower is better after sign
    return X, G


def fill(X, med):
    X = X.copy()
    m = np.isnan(X)
    X[m] = np.take(med, np.where(m)[1])
    return X


def scores(G):
    lo = np.nanmin(G, axis=0)
    hi = np.nanmax(G, axis=0)
    rng = np.where(hi - lo == 0, 1, hi - lo)
    return np.mean((G - lo) / rng, axis=1)


def run(path):
    header, rows = load(path)
    X, G = build(header, rows)
    n = len(rows)
    flagged = []
    model = None
    last_fit = -100
    min_hist = 12
    thr = None
    for i in range(n):
        if i >= min_hist:
            hist = np.arange(i)
            ok = ~np.isnan(G[hist]).any(axis=1)
            hist = hist[ok]
            if len(hist) >= min_hist:
                step = 1 if i < 50 else 5
                if model is None or i - last_fit >= step:
                    med = np.nanmedian(X[:i], axis=0)
                    med = np.where(np.isnan(med), 0, med)
                    s = scores(G[hist])
                    thr = np.quantile(s, 0.25)
                    model = RandomForestRegressor(
                        n_estimators=100, min_samples_leaf=2,
                        random_state=0, n_jobs=-1)
                    model.fit(fill(X[hist], med), s)
                    last_fit = i
                    cur_med = med
                p = model.predict(fill(X[i:i + 1], cur_med))[0]
                if p <= thr:
                    flagged.append(i)
    print("Flagged %d of %d plans as likely top-quarter (low effort, months, defects, risks)."
          % (len(flagged), n))
    print("Flagged rows: %s" % flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
