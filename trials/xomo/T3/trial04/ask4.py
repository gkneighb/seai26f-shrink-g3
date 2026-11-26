import sys
import csv
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

WARMUP = 20
REFIT_EVERY = 5


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if r]
    return header, data


def roles(header):
    feats, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append((i, 1.0 if h.endswith("+") else -1.0))
        else:
            feats.append(i)
    return feats, goals


def tofloat(s):
    try:
        return float(s)
    except ValueError:
        return None


def build_features(data, header, feats):
    """Numeric columns -> floats (nan if missing); symbolic -> category code."""
    cols = []
    for i in feats:
        numeric = header[i][:1].isupper()
        vals = [r[i] if i < len(r) else "?" for r in data]
        if numeric:
            parsed = [tofloat(v) if v != "?" else None for v in vals]
            if all(p is not None or v == "?" for p, v in zip(parsed, vals)):
                cols.append([np.nan if p is None else p for p in parsed])
                continue
        cats = {}
        col = []
        for v in vals:
            if v == "?":
                col.append(np.nan)
            else:
                col.append(float(cats.setdefault(v, len(cats))))
        cols.append(col)
    X = np.array(cols, dtype=float).T if cols else np.zeros((len(data), 0))
    X = np.where(np.isnan(X), -1.0, X)
    return X


def goal_matrix(data, goals):
    G = np.full((len(data), len(goals)), np.nan)
    for r, row in enumerate(data):
        for k, (i, sign) in enumerate(goals):
            v = tofloat(row[i]) if i < len(row) and row[i] != "?" else None
            if v is not None:
                G[r, k] = -v if sign > 0 else v  # now lower is better
    return G


def scores(G):
    lo = np.nanmin(G, axis=0)
    hi = np.nanmax(G, axis=0)
    rng = np.where(hi - lo == 0, 1.0, hi - lo)
    return np.mean((G - lo) / rng, axis=1)


def run(path, show=None):
    header, data = load(path)
    feats, goals = roles(header)
    X = build_features(data, header, feats)
    G = goal_matrix(data, goals)
    n = len(data)
    flagged = []
    model = None
    thresh = None
    last_fit = -1
    for t in range(n):
        if t >= WARMUP and X.shape[1] > 0:
            if model is None or t - last_fit >= REFIT_EVERY:
                Gp = G[:t]
                ok = ~np.isnan(Gp).any(axis=1)
                if ok.sum() >= 8:
                    s = scores(Gp[ok])
                    model = RandomForestRegressor(
                        n_estimators=100, min_samples_leaf=2,
                        random_state=0, n_jobs=1)
                    model.fit(X[:t][ok], s)
                    thresh = np.quantile(s, 0.25)
                    last_fit = t
            if model is not None:
                pred = model.predict(X[t:t + 1])[0]
                if pred <= thresh:
                    flagged.append(t)
    print(f"Processed {n} plans in arrival order; flagged {len(flagged)} "
          f"as likely among the best quarter (low effort, months, defects, risks).")
    print("Flagged rows:", flagged)
    if show:
        for r in show:
            print(f"Row {r}: {'LOOKS LIKE ONE OF THE BEST' if r in flagged else 'not flagged'}")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        sys.exit(1)
    extra = []
    for a in sys.argv[2:]:
        try:
            extra.append(int(a))
        except ValueError:
            pass
    run(sys.argv[1], extra)
