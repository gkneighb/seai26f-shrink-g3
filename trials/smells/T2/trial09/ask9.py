import sys
import json
import math

from ask1 import load
from ask2 import build_features


def outlier_scores(header, rows):
    goals, X = build_features(header, rows)
    n = len(X)
    if n == 0:
        return []
    nf = len(X[0]) if X else 0
    # robust standardisation: median / MAD per column
    cols = []
    for j in range(nf):
        c = sorted(x[j] for x in X)
        med = c[n // 2]
        dev = sorted(abs(v - med) for v in c)
        mad = dev[n // 2]
        if mad < 1e-9:
            mad = (sum(dev) / n) or 1.0
        cols.append((med, mad))
    Z = [[(x[j] - cols[j][0]) / cols[j][1] for j in range(nf)] for x in X]
    # kNN distance outlier score (mean distance to k nearest neighbours)
    k = min(5, max(1, n - 1))
    scores = []
    for i in range(n):
        zi = Z[i]
        ds = []
        for t in range(n):
            if t == i:
                continue
            zt = Z[t]
            ds.append(math.sqrt(sum((a - b) ** 2 for a, b in zip(zi, zt))))
        ds.sort()
        near = ds[:k]
        scores.append((sum(near) / len(near) if near else 0.0, i))
    return scores


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    scores = outlier_scores(header, rows)
    scores.sort(key=lambda s: (-s[0], s[1]))
    top = scores[:5]
    print("Methods least like the rest of the codebase (robust kNN distance over "
          "metrics, goal labels ignored). Very unusual metric profiles can hint at "
          "generated code:")
    for s, i in top:
        print(f"row {i}: strangeness={s:.3f}")
    print("RESULT " + json.dumps({"strange": [i for _, i in top]}))


if __name__ == "__main__":
    main()
