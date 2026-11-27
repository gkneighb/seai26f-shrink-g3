import sys
import csv
import json
import numpy as np


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    # numeric columns: first letter upper case; ignore trailing X; goals excluded from features
    keep = []
    for i, name in enumerate(header):
        if not name or not name[0].isupper():
            continue
        if name.endswith("X") or name.endswith("+") or name.endswith("-"):
            continue
        keep.append(i)
    X = np.full((len(rows), len(keep)), np.nan)
    for r, row in enumerate(rows):
        for j, c in enumerate(keep):
            if c < len(row):
                v = row[c].strip()
                if v == "?" or v == "":
                    continue
                try:
                    X[r, j] = float(v)
                except ValueError:
                    s = v.lower()
                    if s in ("true", "yes"):
                        X[r, j] = 1.0
                    elif s in ("false", "no"):
                        X[r, j] = 0.0
    return header, [header[i] for i in keep], X


def score(X):
    X = X.copy()
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    idx = np.where(np.isnan(X))
    X[idx] = med[idx[1]]
    # robust scaling with log transform for skew
    Xl = np.sign(X) * np.log1p(np.abs(X))
    q1 = np.percentile(Xl, 25, axis=0)
    q3 = np.percentile(Xl, 75, axis=0)
    m = np.median(Xl, axis=0)
    scale = q3 - q1
    sd = Xl.std(axis=0)
    scale = np.where(scale > 1e-9, scale, np.where(sd > 1e-9, sd, 1.0))
    Z = (Xl - m) / scale
    Z = np.clip(Z, -50, 50)
    # Mahalanobis-like distance with shrinkage via PCA
    try:
        from sklearn.ensemble import IsolationForest
        iso = IsolationForest(n_estimators=300, random_state=0).fit(Z)
        s_iso = -iso.score_samples(Z)
    except Exception:
        s_iso = np.zeros(len(Z))
    Zc = Z - Z.mean(axis=0)
    cov = np.cov(Zc, rowvar=False) + 1e-3 * np.eye(Z.shape[1])
    inv = np.linalg.pinv(cov)
    maha = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", Zc, inv, Zc), 0))

    def rank(a):
        return np.argsort(np.argsort(a)) / max(len(a) - 1, 1)

    return rank(s_iso) + rank(maha), s_iso, maha


def main():
    path = sys.argv[1]
    header, cols, X = load(path)
    n = len(X)
    total, s_iso, maha = score(X)
    order = np.argsort(-total, kind="stable")
    top = [int(i) for i in order[:5]]
    print(f"Analysed {n} methods using {len(cols)} numeric features.")
    print("Strangest methods (combined isolation forest + Mahalanobis rank):")
    med = np.nanmedian(X, axis=0)
    mad = np.nanmedian(np.abs(X - med), axis=0)
    mad = np.where(mad > 0, mad, 1.0)
    for r in top:
        dev = np.abs((np.nan_to_num(X[r], nan=0) - med) / mad)
        feats = np.argsort(-dev)[:3]
        desc = ", ".join(f"{cols[j]}={X[r, j]:g} (median {med[j]:g})" for j in feats)
        print(f"  row {r}: iso={s_iso[r]:.3f} maha={maha[r]:.1f}; most unusual: {desc}")
    print("These rows are structurally unlike the rest (extreme size, complexity or "
          "coupling); inspect them to see whether they are generated code.")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
