import sys
import csv
import json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def parse_roles(header):
    feats, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append((i, 1 if h.endswith("+") else -1))
        else:
            feats.append(i)
    return feats, goals


def to_float(s):
    try:
        return float(s)
    except ValueError:
        return None


def build_features(rows, feats):
    cats = {i: {} for i in feats}
    X = np.full((len(rows), len(feats)), np.nan)
    for r, row in enumerate(rows):
        for j, c in enumerate(feats):
            s = row[c].strip() if c < len(row) else "?"
            if s == "?" or s == "":
                continue
            v = to_float(s)
            if v is None:
                v = cats[c].setdefault(s, len(cats[c]))
            X[r, j] = v
    return X


def run(path):
    from sklearn.ensemble import RandomForestRegressor
    header, rows = load(path)
    feats, goals = parse_roles(header)
    gi, sign = goals[0]
    X = build_features(rows, feats)
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    X = np.where(np.isnan(X), med, X)
    # y: lower is better after sign adjustment
    y = np.full(len(rows), np.nan)
    for r, row in enumerate(rows):
        v = to_float(row[gi].strip()) if gi < len(row) else None
        if v is not None:
            y[r] = -sign * v

    flagged = []
    model = None
    last_fit = 0
    seen_idx = []
    warm = 15
    for r in range(len(rows)):
        if len(seen_idx) >= warm:
            if model is None or len(seen_idx) - last_fit >= 5:
                model = RandomForestRegressor(n_estimators=100, min_samples_leaf=2,
                                              random_state=0, n_jobs=-1)
                model.fit(X[seen_idx], y[seen_idx])
                last_fit = len(seen_idx)
            thr = np.quantile(y[seen_idx], 0.25)
            pred = model.predict(X[r:r + 1])[0]
            if pred <= thr:
                flagged.append(r)
        if not np.isnan(y[r]):
            seen_idx.append(r)

    print(f"Rows processed: {len(rows)}; flagged as likely cheap (best quarter): {len(flagged)}")
    print("Flagged rows:", flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    run(sys.argv[1])
