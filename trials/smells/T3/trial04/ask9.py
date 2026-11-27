import sys
import csv
import json
import numpy as np


def parse(v):
    v = v.strip()
    if v == "?" or v == "":
        return np.nan
    low = v.lower()
    if low == "true":
        return 1.0
    if low == "false":
        return 0.0
    try:
        return float(v)
    except ValueError:
        return np.nan


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    keep = []
    for i, name in enumerate(header):
        if not name or not name[0].isupper():
            continue
        if name[-1] in "+-" or name[-1] == "X":
            continue
        keep.append(i)
    X = np.array([[parse(row[i]) if i < len(row) else np.nan for i in keep] for row in rows], dtype=float)
    return [header[i] for i in keep], X


def score(X):
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0, med)
    idx = np.where(np.isnan(X))
    X = X.copy()
    X[idx] = np.take(med, idx[1])
    X = np.sign(X) * np.log1p(np.abs(X))
    med = np.median(X, axis=0)
    q75, q25 = np.percentile(X, 75, axis=0), np.percentile(X, 25, axis=0)
    scale = q75 - q25
    sd = X.std(axis=0)
    scale = np.where(scale > 1e-9, scale, np.where(sd > 1e-9, sd, 1.0))
    Z = (X - med) / scale
    Z = np.clip(Z, -50, 50)
    from sklearn.ensemble import IsolationForest
    iso = IsolationForest(n_estimators=300, random_state=0).fit(Z)
    s_iso = -iso.score_samples(Z)
    zmax = np.sort(np.abs(Z), axis=1)[:, -3:].mean(axis=1)

    def rank(a):
        return np.argsort(np.argsort(a)) / max(len(a) - 1, 1)

    return rank(s_iso) + 0.5 * rank(zmax) + 1e-3 * s_iso, Z


def main():
    path = sys.argv[1]
    names, X = load(path)
    n = X.shape[0]
    if len(sys.argv) > 2:
        cand = [int(a) for a in sys.argv[2:] if a.isdigit() and int(a) < n]
    else:
        cand = list(range(n))
    cand = np.array(cand, dtype=int)
    s, Z = score(X[cand])
    order = np.argsort(-s, kind="stable")[:5]
    top = [int(cand[i]) for i in order]
    print("Most unusual methods (possible generated code or outliers), strangest first:")
    for i in order:
        z = Z[i]
        feats = np.argsort(-np.abs(z))[:3]
        desc = ", ".join(f"{names[j]}={X[cand[i], j]:g}" for j in feats)
        print(f"row {int(cand[i])}: score {s[i]:.3f}; most extreme: {desc}")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
