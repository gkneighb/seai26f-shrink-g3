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


def build_matrix(header, rows):
    # numeric columns: first letter upper case; skip trailing X; skip goals (+/-)
    cols = []
    for i, name in enumerate(header):
        if not name:
            continue
        if name[0].isupper() and not name.endswith("X") and not name.endswith("+") and not name.endswith("-"):
            cols.append(i)
    X = np.full((len(rows), len(cols)), np.nan)
    for r, row in enumerate(rows):
        for j, c in enumerate(cols):
            if c < len(row):
                v = row[c].strip()
                if v != "?" and v != "":
                    try:
                        X[r, j] = float(v)
                    except ValueError:
                        pass
    return cols, X


def score(X):
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    idx = np.where(np.isnan(X))
    X = X.copy()
    X[idx] = np.take(med, idx[1])
    # robust scaling
    q1 = np.percentile(X, 25, axis=0)
    q3 = np.percentile(X, 75, axis=0)
    iqr = q3 - q1
    sd = X.std(axis=0)
    scale = np.where(iqr > 0, iqr, np.where(sd > 0, sd, 1.0))
    Z = (X - med) / scale
    Z = np.clip(Z, -50, 50)
    Z = np.sign(Z) * np.log1p(np.abs(Z))
    try:
        from sklearn.ensemble import IsolationForest
        iso = IsolationForest(n_estimators=300, random_state=0).fit(Z)
        s1 = -iso.score_samples(Z)
    except Exception:
        s1 = np.zeros(len(Z))
    # Mahalanobis-ish with regularized covariance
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
    cols, X = build_matrix(header, rows)
    total, s1, s2 = score(X)
    order = list(np.argsort(-total, kind="stable"))
    if len(sys.argv) > 2:
        pass
    top = [int(i) for i in order[:5]]
    print("Most unusual methods (compared to the rest of the codebase), strangest first:")
    for i in top:
        print(f"row {i}: combined rank score {total[i]:.3f}, isolation {s1[i]:.3f}, mahalanobis {s2[i]:.1f}")
    print("Unusual methods are those with extreme size/complexity/coupling or unusual class structure;")
    print("very large, flat or repetitive profiles may indicate generated code.")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
