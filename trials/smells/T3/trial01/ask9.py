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


def build_matrix(header, rows):
    keep = []
    for i, name in enumerate(header):
        if not name:
            continue
        if not name[0].isupper():
            continue
        if name.endswith("X"):
            continue
        if name.endswith("+") or name.endswith("-"):
            continue  # goals are not inputs
        keep.append(i)
    X = np.full((len(rows), len(keep)), np.nan)
    for r, row in enumerate(rows):
        for c, i in enumerate(keep):
            if i < len(row):
                v = row[i].strip()
                if v != "?" and v != "":
                    try:
                        X[r, c] = float(v)
                    except ValueError:
                        pass
    med = np.nanmedian(np.where(np.isnan(X), np.nan, X), axis=0)
    med = np.where(np.isnan(med), 0, med)
    idx = np.where(np.isnan(X))
    X[idx] = med[idx[1]]
    return X, [header[i] for i in keep]


def score(X):
    med = np.median(X, axis=0)
    q75, q25 = np.percentile(X, 75, axis=0), np.percentile(X, 25, axis=0)
    scale = q75 - q25
    sd = X.std(axis=0)
    scale = np.where(scale > 0, scale, np.where(sd > 0, sd, 1.0))
    Z = (X - med) / scale
    Z = np.clip(Z, -50, 50)
    iso = IsolationForest(n_estimators=300, random_state=0).fit(Z)
    s_iso = -iso.score_samples(Z)
    s_rob = np.sort(np.abs(Z), axis=1)[:, -3:].mean(axis=1)
    def rank(a):
        return np.argsort(np.argsort(a)).astype(float)
    combined = rank(s_iso) + rank(s_rob)
    combined = combined + 1e-6 * s_iso
    return combined, s_iso, Z


def main():
    path = sys.argv[1]
    header, rows = load(path)
    X, names = build_matrix(header, rows)
    combined, s_iso, Z = score(X)
    cand = list(range(len(rows)))
    if len(sys.argv) > 2:
        try:
            sel = [int(a) for a in sys.argv[2:]]
            sel = [r for r in sel if 0 <= r < len(rows)]
            if sel:
                cand = sel
        except ValueError:
            pass
    order = sorted(cand, key=lambda r: -combined[r])[:5]
    print(f"Rows analysed: {len(rows)}; features used: {len(names)}")
    print("Strangest methods (isolation forest + robust z-score):")
    for r in order:
        top = np.argsort(-np.abs(Z[r]))[:3]
        desc = ", ".join(f"{names[j]}={X[r, j]:g}" for j in top)
        print(f"  row {r}: anomaly={s_iso[r]:.3f}; most unusual: {desc}")
    print("Very large, deeply nested or highly coupled outliers are candidates for generated code.")
    print("RESULT " + json.dumps({"strange": [int(r) for r in order]}))


if __name__ == "__main__":
    main()
