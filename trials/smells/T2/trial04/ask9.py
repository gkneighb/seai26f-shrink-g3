import sys
import json
import math

from ask1 import load, num
from ask2 import feature_columns

K = 5
TOP = 5
MAX_REF = 1500


def median(v):
    s = sorted(v)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def build(header, rows):
    cols = feature_columns(header)
    raw = []
    for c in cols:
        raw.append([num(r[c]) if c < len(r) else None for r in rows])
    names, mat = [], []
    for c, vals in zip(cols, raw):
        known = [v for v in vals if v is not None]
        if not known:
            continue
        med = median(known)
        mad = median([abs(v - med) for v in known])
        scale = mad * 1.4826
        if scale <= 0:
            mean = sum(known) / len(known)
            sd = math.sqrt(sum((v - mean) ** 2 for v in known) / len(known))
            scale = sd
        if scale <= 0:
            continue
        col = []
        for v in vals:
            z = 0.0 if v is None else (v - med) / scale
            col.append(math.copysign(math.log1p(abs(z)), z))
        names.append(header[c])
        mat.append(col)
    n = len(rows)
    X = [[mat[j][i] for j in range(len(mat))] for i in range(n)]
    return names, X


def analyse(path):
    header, rows = load(path)
    names, X = build(header, rows)
    n = len(X)
    if n == 0 or not names:
        return [], [], names, X
    step = max(1, n // MAX_REF)
    ref = list(range(0, n, step))
    scores = []
    for i in range(n):
        xi = X[i]
        d = []
        for j in ref:
            if j == i:
                continue
            xj = X[j]
            d.append(math.sqrt(sum((a - b) ** 2 for a, b in zip(xi, xj))))
        d.sort()
        near = d[:K]
        scores.append(sum(near) / len(near) if near else 0.0)
    order = sorted(range(n), key=lambda i: (-scores[i], i))
    return order[:TOP], scores, names, X


def main():
    path = sys.argv[1]
    top, scores, names, X = analyse(path)
    print("Methods least like the rest of the codebase (rows from 0), strangest first.")
    print("Unsupervised: robust-scaled metrics, distance to nearest neighbours;")
    print("goal labels were not used.")
    for i in top:
        dev = sorted(range(len(names)), key=lambda j: -abs(X[i][j]))[:4]
        why = ", ".join(f"{names[j]} ({'high' if X[i][j] > 0 else 'low'})" for j in dev)
        print(f"row {i}: oddness={scores[i]:.3f}; most unusual: {why}")
    print("Rows with extreme size/complexity or odd combinations of metrics are "
          "candidates for generated code; check them by hand.")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
