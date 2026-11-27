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


def build(header, rows):
    goal = [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]
    gi = goal[0]
    feats = [i for i, h in enumerate(header)
             if i not in goal and not h.endswith("X")]
    cats = {i: {} for i in feats}
    X = np.full((len(rows), len(feats)), np.nan)
    y = np.full(len(rows), np.nan)
    for r, row in enumerate(rows):
        for j, c in enumerate(feats):
            v = row[c].strip() if c < len(row) else "?"
            if v == "?" or v == "":
                continue
            try:
                X[r, j] = float(v)
            except ValueError:
                m = cats[c]
                if v not in m:
                    m[v] = len(m)
                X[r, j] = m[v]
        v = row[gi].strip() if gi < len(row) else "?"
        try:
            y[r] = float(v) if v != "?" else np.nan
        except ValueError:
            pass
    sign = 1.0 if header[gi].endswith("-") else -1.0
    return X, y * sign


def run(path):
    header, rows = load(path)
    X, y = build(header, rows)
    n = len(rows)
    warm = 12
    flagged = []
    model = None
    med = None
    for i in range(n):
        known = [k for k in range(i) if not np.isnan(y[k])]
        if len(known) >= warm:
            if model is None or i % 5 == 0:
                Xt = X[known]
                med = np.nanmedian(Xt, axis=0)
                med = np.where(np.isnan(med), 0, med)
                Xt = np.where(np.isnan(Xt), med, Xt)
                model = RandomForestRegressor(n_estimators=100, random_state=0, n_jobs=-1)
                model.fit(Xt, y[known])
                thr = np.quantile(y[known], 0.25)
            else:
                thr = np.quantile(y[known], 0.25)
            xi = np.where(np.isnan(X[i]), med, X[i]).reshape(1, -1)
            if model.predict(xi)[0] <= thr:
                flagged.append(i)
    return n, flagged


def main():
    path = sys.argv[1]
    n, flagged = run(path)
    print(f"Processed {n} configs in arrival order; flagged {len(flagged)} as likely cheap "
          f"(predicted bill in the lowest quarter of those seen so far).")
    print("Flagged rows:", flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
