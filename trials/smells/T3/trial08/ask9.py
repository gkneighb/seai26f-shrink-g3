import sys
import csv
import json
import numpy as np
from sklearn.ensemble import IsolationForest


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def pick_columns(header):
    idx = []
    for i, h in enumerate(header):
        if not h:
            continue
        if h[-1] in "+-":
            continue
        if h[-1] == "X":
            continue
        if not h[0].isupper():
            continue
        idx.append(i)
    return idx


def build_matrix(rows, idx):
    X = np.full((len(rows), len(idx)), np.nan)
    for r, row in enumerate(rows):
        for c, i in enumerate(idx):
            if i < len(row):
                v = row[i].strip()
                if v == "?" or v == "":
                    continue
                try:
                    X[r, c] = float(v)
                except ValueError:
                    pass
    med = np.nanmedian(np.where(np.isnan(X), np.nan, X), axis=0)
    med = np.where(np.isnan(med), 0, med)
    X = np.where(np.isnan(X), med, X)
    return X


def robust_z(X):
    med = np.median(X, axis=0)
    q1, q3 = np.percentile(X, [25, 75], axis=0)
    scale = q3 - q1
    sd = X.std(axis=0)
    scale = np.where(scale > 0, scale, np.where(sd > 0, sd, 1.0))
    return (X - med) / scale


def score(X):
    Xl = np.sign(X) * np.log1p(np.abs(X))
    iso = IsolationForest(n_estimators=300, random_state=0).fit(Xl)
    s_iso = -iso.score_samples(Xl)
    Z = np.abs(robust_z(Xl))
    s_z = np.sort(Z, axis=1)[:, -3:].mean(axis=1)

    def rank(a):
        return np.argsort(np.argsort(a)) / max(len(a) - 1, 1)

    return rank(s_iso) + rank(s_z) + 0.001 * s_iso, Z


def main():
    path = sys.argv[1]
    header, rows = load(path)
    idx = pick_columns(header)
    X = build_matrix(rows, idx)
    s, Z = score(X)
    cand = list(range(len(rows)))
    if len(sys.argv) > 2:
        sel = []
        for a in sys.argv[2:]:
            try:
                n = int(a)
                if 0 <= n < len(rows):
                    sel.append(n)
            except ValueError:
                pass
        if sel:
            cand = sel
    order = sorted(cand, key=lambda i: -s[i])[:5]
    names = [header[i] for i in idx]
    print("Strangest methods (outliers vs. the rest of the codebase):")
    for r in order:
        top = np.argsort(-Z[r])[:4]
        desc = ", ".join(f"{names[c]}={X[r, c]:g}" for c in top)
        print(f"row {r}: score {s[r]:.3f}; most unusual: {desc}")
    print("Extreme sizes/complexity with unusual structure may suggest generated code.")
    print("RESULT " + json.dumps({"strange": [int(r) for r in order]}))


if __name__ == "__main__":
    main()
