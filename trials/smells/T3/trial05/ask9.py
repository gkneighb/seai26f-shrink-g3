import sys
import csv
import json

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    # numeric columns: first letter upper case, not trailing X, not goals
    cols = []
    for i, name in enumerate(header):
        if not name or not name[0].isupper():
            continue
        if name.endswith("X") or name.endswith("+") or name.endswith("-"):
            continue
        cols.append(i)
    data = np.full((len(rows), len(cols)), np.nan)
    for r, row in enumerate(rows):
        for j, c in enumerate(cols):
            if c < len(row):
                v = row[c].strip()
                if v == "?" or v == "":
                    continue
                try:
                    data[r, j] = float(v)
                except ValueError:
                    if v.lower() == "true":
                        data[r, j] = 1.0
                    elif v.lower() == "false":
                        data[r, j] = 0.0
    return header, cols, data


def strangest(data, k=5):
    X = data.copy()
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    idx = np.where(np.isnan(X))
    X[idx] = med[idx[1]]
    keep = X.std(axis=0) > 0
    X = X[:, keep]
    Xs = RobustScaler().fit_transform(X)
    Xs = np.clip(Xs, -50, 50)
    Xs = np.sign(Xs) * np.log1p(np.abs(Xs))
    iso = IsolationForest(n_estimators=300, random_state=0).fit(Xs)
    s = -iso.score_samples(Xs)
    # combine with mean absolute deviation score
    d = np.abs(Xs).mean(axis=1)
    def rank(a):
        return np.argsort(np.argsort(a))
    comb = rank(s) + rank(d)
    comb = comb + s * 1e-6
    order = np.argsort(-comb, kind="stable")
    return order[:k], s


def main():
    path = sys.argv[1]
    header, cols, data = load(path)
    top, s = strangest(data)
    print("Most unusual methods (anomaly analysis over numeric metrics, "
          "isolation forest + robust deviation):")
    for r in top:
        print(f"row {int(r)}: anomaly score {s[r]:.3f}")
    print("Rows with extreme size/complexity/attribute-access metrics are "
          "candidates for generated code.")
    print("RESULT " + json.dumps({"strange": [int(r) for r in top]}))


if __name__ == "__main__":
    main()
