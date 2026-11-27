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


def tofloat(s):
    try:
        s = s.strip()
        if s == "?" or s == "":
            return np.nan
        return float(s)
    except Exception:
        return np.nan


def build(header, rows):
    feat_idx, goal_idx = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("-") or h.endswith("+"):
            goal_idx.append(i)
        elif h[0].isupper():
            feat_idx.append(i)
    X = np.array([[tofloat(r[i]) if i < len(r) else np.nan for i in feat_idx] for r in rows], float)
    # drop non-numeric columns (all nan)
    keep = [j for j in range(X.shape[1]) if not np.all(np.isnan(X[:, j]))]
    X = X[:, keep]
    G = np.array([[tofloat(r[i]) if i < len(r) else np.nan for i in goal_idx] for r in rows], float)
    signs = np.array([1.0 if header[i].endswith("-") else -1.0 for i in goal_idx])
    return X, G * signs  # all minimised


def scores(G):
    lo = np.nanmin(G, axis=0)
    hi = np.nanmax(G, axis=0)
    rng = np.where(hi - lo == 0, 1, hi - lo)
    return np.nanmean((G - lo) / rng, axis=1)


def run(path, show=None):
    header, rows = load(path)
    X, G = build(header, rows)
    n = len(rows)
    flagged = []
    model = None
    thr = None
    last_fit = -1
    warm = 12
    for i in range(n):
        if i >= warm:
            ok = ~np.isnan(G[:i]).any(axis=1)
            idx = np.where(ok)[0]
            if len(idx) >= warm:
                if model is None or i - last_fit >= max(1, i // 20):
                    s = scores(G[idx])
                    Xt = X[idx]
                    med = np.nanmedian(X[:i], axis=0)
                    med = np.where(np.isnan(med), 0, med)
                    Xt = np.where(np.isnan(Xt), med, Xt)
                    model = RandomForestRegressor(n_estimators=60, min_samples_leaf=2,
                                                  random_state=0, n_jobs=1)
                    model.fit(Xt, s)
                    thr = np.quantile(model.predict(Xt), 0.25)
                    last_fit = i
                    meds = med
                x = np.where(np.isnan(X[i]), meds, X[i]).reshape(1, -1)
                if model.predict(x)[0] <= thr:
                    flagged.append(i)
    print(f"Rows seen: {n}. Flagged {len(flagged)} plans as likely top-quarter "
          f"(judged on inputs only, using earlier rows' results).")
    if show:
        for r in show:
            if 0 <= r < n:
                print(f"Row {r}: {'looks like one of the best' if r in flagged else 'not flagged'}")
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        sys.exit(1)
    show = []
    for a in sys.argv[2:]:
        try:
            show.append(int(a))
        except ValueError:
            pass
    run(sys.argv[1], show)
