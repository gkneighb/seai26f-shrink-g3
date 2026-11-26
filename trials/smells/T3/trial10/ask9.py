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
    # roles: numeric if first letter upper case; ignore trailing X; goals excluded from features
    keep = []
    for i, name in enumerate(header):
        if not name:
            continue
        if name.endswith("X"):
            continue
        if name.endswith("+") or name.endswith("-"):
            continue
        if name[0].isupper():
            keep.append(i)
    data = np.full((len(rows), len(keep)), np.nan)
    for r, row in enumerate(rows):
        for c, i in enumerate(keep):
            if i < len(row):
                v = row[i].strip()
                if v == "?" or v == "":
                    continue
                try:
                    data[r, c] = float(v)
                except ValueError:
                    pass
    return header, keep, data


def score(data):
    X = data.copy()
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    idx = np.where(np.isnan(X))
    X[idx] = med[idx[1]]
    # robust scaling
    q1 = np.percentile(X, 25, axis=0)
    q3 = np.percentile(X, 75, axis=0)
    scale = q3 - q1
    sd = X.std(axis=0)
    scale = np.where(scale > 0, scale, np.where(sd > 0, sd, 1))
    Z = (X - np.median(X, axis=0)) / scale
    Z = np.clip(Z, -50, 50)
    Z = np.sign(Z) * np.log1p(np.abs(Z))
    iso = IsolationForest(n_estimators=300, random_state=0).fit(Z)
    s1 = -iso.score_samples(Z)
    # mahalanobis-like with regularised covariance
    Zc = Z - Z.mean(axis=0)
    cov = np.cov(Zc, rowvar=False) + np.eye(Z.shape[1]) * 1e-3
    inv = np.linalg.pinv(cov)
    s2 = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", Zc, inv, Zc), 0))

    def rank(a):
        return np.argsort(np.argsort(a)) / max(len(a) - 1, 1)

    return rank(s1) + rank(s2) + 0.001 * s1


def main():
    path = sys.argv[1]
    header, keep, data = load(path)
    s = score(data)
    order = list(np.argsort(-s))
    top = [int(i) for i in order[:5]]
    print(f"Analysed {data.shape[0]} methods using {data.shape[1]} numeric features.")
    print("Strangest methods (row numbers, most unusual first), by isolation forest + Mahalanobis rank:")
    for i in top:
        dev = []
        col = data[:, :]
        med = np.nanmedian(col, axis=0)
        q1 = np.nanpercentile(col, 25, axis=0)
        q3 = np.nanpercentile(col, 75, axis=0)
        sc = np.where(q3 - q1 > 0, q3 - q1, 1)
        z = np.nan_to_num((data[i] - med) / sc)
        for j in np.argsort(-np.abs(z))[:3]:
            dev.append(f"{header[keep[j]]}={data[i, j]:g}")
        print(f"  row {i}: score {s[i]:.3f}; most extreme: {', '.join(dev)}")
    print("These methods differ most from the rest of the codebase; check them for generated code.")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
