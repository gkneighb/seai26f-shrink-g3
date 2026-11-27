import sys
import csv
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

MIN_HISTORY = 20


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [r for r in rows[1:] if r]
    return header, data


def to_float(s):
    s = s.strip()
    if s == "?" or s == "":
        return np.nan
    try:
        return float(s)
    except ValueError:
        return None


def build(header, data):
    goal_idx = [i for i, h in enumerate(header) if h[-1] in "+-"]
    feat_idx = [i for i, h in enumerate(header)
                if h[-1] not in "+-" and h[-1] != "X"]
    # symbolic columns: encode by category codes
    cats = {}
    X = np.full((len(data), len(feat_idx)), np.nan)
    for j, c in enumerate(feat_idx):
        for r, row in enumerate(data):
            v = row[c] if c < len(row) else "?"
            f = to_float(v)
            if f is None:
                d = cats.setdefault(c, {})
                f = d.setdefault(v.strip(), float(len(d)))
            X[r, j] = f
    Y = np.full((len(data), len(goal_idx)), np.nan)
    signs = []
    for k, c in enumerate(goal_idx):
        signs.append(-1.0 if header[c].endswith("+") else 1.0)
        for r, row in enumerate(data):
            f = to_float(row[c]) if c < len(row) else np.nan
            Y[r, k] = np.nan if f is None else f
    return X, Y * np.array(signs)


def scores(Yh):
    lo = np.nanmin(Yh, axis=0)
    hi = np.nanmax(Yh, axis=0)
    rng = np.where(hi - lo > 0, hi - lo, 1.0)
    return np.mean((Yh - lo) / rng, axis=1)


def run(path):
    header, data = load(path)
    X, Y = build(header, data)
    n = len(data)
    flagged = []
    model = None
    thresh = None
    med = None
    last_fit = 0
    for i in range(n):
        if i >= MIN_HISTORY:
            if model is None or i - last_fit >= max(5, i // 10):
                Xh = X[:i]
                Yh = Y[:i]
                ok = ~np.isnan(Yh).any(axis=1)
                if ok.sum() >= MIN_HISTORY:
                    med = np.nanmedian(Xh, axis=0)
                    med = np.where(np.isnan(med), 0.0, med)
                    Xf = np.where(np.isnan(Xh[ok]), med, Xh[ok])
                    s = scores(Yh[ok])
                    model = RandomForestRegressor(
                        n_estimators=100, min_samples_leaf=2, oob_score=True,
                        bootstrap=True, random_state=0, n_jobs=1)
                    model.fit(Xf, s)
                    oob = model.oob_prediction_
                    thresh = np.quantile(oob, 0.25)
                    last_fit = i
            if model is not None:
                x = np.where(np.isnan(X[i]), med, X[i]).reshape(1, -1)
                if model.predict(x)[0] <= thresh:
                    flagged.append(i)
    print("Rows examined: %d; flagged as likely top-quarter: %d" % (n, len(flagged)))
    print("Flagged rows (judged on arrival, before goals were known): %s" % flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
