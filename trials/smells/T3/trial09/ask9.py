import sys
import csv
import json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    return header, rows


def build_matrix(header, rows):
    # numeric columns: first letter upper case; skip trailing X; skip goals (+/-)
    cols = []
    for i, name in enumerate(header):
        if not name or not name[0].isupper():
            continue
        if name.endswith("X") or name.endswith("+") or name.endswith("-"):
            continue
        cols.append(i)
    X = np.full((len(rows), len(cols)), np.nan)
    for r, row in enumerate(rows):
        for j, c in enumerate(cols):
            if c < len(row):
                v = row[c].strip()
                if v == "?" or v == "":
                    continue
                try:
                    X[r, j] = float(v)
                except ValueError:
                    pass
    return X, [header[c] for c in cols]


def score(X):
    X = X.copy()
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    idx = np.where(np.isnan(X))
    X[idx] = med[idx[1]]
    # robust scaling with log transform for skewed counts
    X = np.sign(X) * np.log1p(np.abs(X))
    q1 = np.percentile(X, 25, axis=0)
    q3 = np.percentile(X, 75, axis=0)
    mu = np.median(X, axis=0)
    scale = q3 - q1
    sd = X.std(axis=0)
    scale = np.where(scale > 1e-9, scale, np.where(sd > 1e-9, sd, 1.0))
    Z = (X - mu) / scale
    Z = np.clip(Z, -50, 50)
    try:
        from sklearn.ensemble import IsolationForest
        iso = IsolationForest(n_estimators=300, random_state=0).fit(Z)
        s1 = -iso.score_samples(Z)
    except Exception:
        s1 = np.zeros(len(Z))
    # mahalanobis-like via PCA-regularized covariance
    Zc = Z - Z.mean(axis=0)
    cov = np.cov(Zc, rowvar=False) + 1e-3 * np.eye(Z.shape[1])
    inv = np.linalg.pinv(cov)
    s2 = np.einsum("ij,jk,ik->i", Zc, inv, Zc)

    def rank(a):
        return np.argsort(np.argsort(a)) / max(len(a) - 1, 1)

    return rank(s1) + rank(s2), s1, s2


def main():
    path = sys.argv[1]
    header, rows = load(path)
    X, names = build_matrix(header, rows)
    if len(rows) == 0:
        print('RESULT {"strange": []}')
        return
    total, s1, s2 = score(X)
    order = list(np.argsort(-total, kind="stable"))
    top = [int(i) for i in order[:5]]
    print(f"Analysed {len(rows)} methods over {len(names)} numeric features.")
    print("Strangest methods (combined isolation forest + Mahalanobis rank):")
    for i in top:
        row = X[i]
        z = (row - np.nanmedian(X, axis=0)) / (np.nanstd(X, axis=0) + 1e-9)
        k = np.argsort(-np.abs(z))[:3]
        desc = ", ".join(f"{names[j]}={row[j]:g}" for j in k)
        print(f"  row {i}: iso={s1[i]:.3f} maha={s2[i]:.1f}; notable: {desc}")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
