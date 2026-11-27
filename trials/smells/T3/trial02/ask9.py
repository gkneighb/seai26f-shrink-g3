import sys
import csv
import json
import numpy as np
from sklearn.ensemble import IsolationForest


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def numeric_columns(header):
    cols = []
    for i, name in enumerate(header):
        if not name or not name[0].isupper():
            continue
        if name.endswith("X") or name.endswith("+") or name.endswith("-"):
            continue
        cols.append(i)
    return cols


def build_matrix(rows, cols):
    X = np.full((len(rows), len(cols)), np.nan)
    for r, row in enumerate(rows):
        for c, j in enumerate(cols):
            if j < len(row):
                v = row[j].strip()
                if v != "?" and v != "":
                    try:
                        X[r, c] = float(v)
                    except ValueError:
                        pass
    med = np.nanmedian(np.where(np.isnan(X), np.nan, X), axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    idx = np.where(np.isnan(X))
    X[idx] = med[idx[1]]
    return X


def robust_scale(X):
    med = np.median(X, axis=0)
    q1, q3 = np.percentile(X, [25, 75], axis=0)
    scale = q3 - q1
    std = X.std(axis=0)
    scale = np.where(scale == 0, std, scale)
    scale = np.where(scale == 0, 1.0, scale)
    return (X - med) / scale


def score(X):
    Z = robust_scale(X)
    Z = np.sign(Z) * np.log1p(np.abs(Z))
    iso = IsolationForest(n_estimators=300, random_state=0)
    iso.fit(Z)
    s = -iso.score_samples(Z)
    return s, Z


def main():
    path = sys.argv[1]
    subset = None
    if len(sys.argv) > 2:
        subset = [int(a) for a in sys.argv[2:] if a.strip().lstrip("-").isdigit()]
    header, rows = load(path)
    cols = numeric_columns(header)
    X = build_matrix(rows, cols)
    s, Z = score(X)
    cand = list(range(len(rows))) if subset is None else [i for i in subset if 0 <= i < len(rows)]
    order = sorted(cand, key=lambda i: (-s[i], i))
    top = order[:5]
    print("Strangest methods (isolation forest on robust-scaled code metrics):")
    for i in top:
        dev = np.argsort(-np.abs(Z[i]))[:3]
        feats = ", ".join("%s=%g" % (header[cols[d]], X[i, d]) for d in dev)
        print("row %d score %.3f; most unusual: %s" % (i, s[i], feats))
    print("Rows with extreme size/complexity and unusual attribute patterns may be generated code; "
          "review these manually.")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
