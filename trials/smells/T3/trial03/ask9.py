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
    cols = []
    for j, name in enumerate(header):
        if not name:
            continue
        if name.endswith("X"):
            continue
        if name.endswith("+") or name.endswith("-"):
            continue  # goals, not features
        if not name[0].isupper():
            continue  # symbolic column
        cols.append(j)
    X = np.full((len(rows), len(cols)), np.nan)
    for i, r in enumerate(rows):
        for k, j in enumerate(cols):
            if j < len(r):
                v = r[j].strip()
                if v != "?" and v != "":
                    try:
                        X[i, k] = float(v)
                    except ValueError:
                        pass
    med = np.nanmedian(np.where(np.isnan(X), np.nan, X), axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    idx = np.where(np.isnan(X))
    X[idx] = med[idx[1]]
    names = [header[j] for j in cols]
    return X, names


def robust_z(X):
    Xl = np.sign(X) * np.log1p(np.abs(X))
    med = np.median(Xl, axis=0)
    mad = np.median(np.abs(Xl - med), axis=0) * 1.4826
    sd = Xl.std(axis=0)
    scale = np.where(mad > 1e-9, mad, np.where(sd > 1e-9, sd, 1.0))
    z = (Xl - med) / scale
    return np.clip(z, -10, 10), Xl


def score(X):
    z, Xl = robust_z(X)
    zs = np.sqrt((z ** 2).mean(axis=1))
    iso = IsolationForest(n_estimators=300, random_state=0)
    iso.fit(Xl)
    isos = -iso.score_samples(Xl)

    def rank(a):
        return np.argsort(np.argsort(a)) / max(len(a) - 1, 1)

    return rank(zs) + rank(isos) + 0.001 * rank(zs), z


def main():
    path = sys.argv[1]
    header, rows = load(path)
    X, names = build_matrix(header, rows)
    if len(rows) == 0:
        print('RESULT {"strange": []}')
        return
    s, z = score(X)
    cand = list(range(len(rows)))
    if len(sys.argv) > 2:
        try:
            sel = [int(a) for a in sys.argv[2:]]
            cand = [i for i in sel if 0 <= i < len(rows)]
        except ValueError:
            pass
    order = sorted(cand, key=lambda i: -s[i])
    top = order[:5]
    print("Most unusual methods (compared to the rest of the codebase), strangest first:")
    for i in top:
        dev = np.argsort(-np.abs(z[i]))[:4]
        why = ", ".join(f"{names[k]}={X[i, k]:g} (z={z[i, k]:+.1f})" for k in dev)
        print(f"  row {i}: score={s[i]:.3f}; unusual: {why}")
    print("These are statistical outliers (isolation forest + robust z-scores); "
          "unusually large or oddly shaped methods are often generated code, "
          "but this should be confirmed by reading them.")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
