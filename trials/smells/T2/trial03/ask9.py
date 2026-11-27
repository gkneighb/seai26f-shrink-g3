import sys
import math
import json

from ask1 import load, num
from ask2 import feature_columns


def strange(header, rows, k=5, top=5):
    feats = feature_columns(header)
    n = len(rows)
    cols = []
    for i in feats:
        vals = [num(r[i]) if i < len(r) else None for r in rows]
        present = sorted(v for v in vals if v is not None)
        if not present:
            continue
        med = present[len(present) // 2]
        t = [math.log1p(max(v if v is not None else med, 0.0)) for v in vals]
        m = sum(t) / n
        sd = math.sqrt(sum((a - m) ** 2 for a in t) / n)
        if sd < 1e-12:
            continue
        cols.append((header[i], [(a - m) / sd for a in t]))
    vecs = [[c[1][r] for c in cols] for r in range(n)]
    scores = []
    kk = max(1, min(k, n - 1))
    for a in range(n):
        va = vecs[a]
        ds = []
        for b in range(n):
            if a == b:
                continue
            vb = vecs[b]
            ds.append(sum((x - y) ** 2 for x, y in zip(va, vb)))
        ds.sort()
        near = ds[:kk]
        scores.append(sum(math.sqrt(d) for d in near) / len(near) if near else 0.0)
    order = sorted(range(n), key=lambda r: (-scores[r], r))[:top]
    # which features make each row odd
    why = {}
    for r in order:
        zs = sorted(((abs(c[1][r]), name) for name, c in
                     ((c[0], c) for c in cols)), reverse=True)[:3]
        why[r] = [name for _, name in zs]
    return order, scores, why


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    if not rows:
        print("No data.")
        print("RESULT " + json.dumps({"strange": []}))
        return
    order, scores, why = strange(header, rows)
    col = {h: i for i, h in enumerate(header)}
    print("Methods least like the rest of the codebase (unsupervised: log-scaled "
          "metrics, distance to 5 nearest neighbours; smell labels ignored):")
    for r in order:
        loc = rows[r][col["LOC_method"]] if "LOC_method" in col and col["LOC_method"] < len(rows[r]) else "?"
        print(f"row {r}: oddness={scores[r]:.2f} LOC={loc}; most unusual: "
              + ", ".join(why[r]))
    print("Unusual shapes (very large, flat, or odd metric combinations) can hint at "
          "generated code, but the data cannot confirm that; inspect these rows.")
    print("RESULT " + json.dumps({"strange": order}))


if __name__ == "__main__":
    main()
