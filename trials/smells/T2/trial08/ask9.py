import sys
import json
import math

from ask1 import load, num
from ask2 import prepare, build_vectors


def strangest(header, rows, k=5):
    goals, feats = prepare(header, rows)
    # log-transform features, then robust z-scores (median / MAD)
    cols = []
    for i in feats:
        vals = [num(r[i]) if i < len(r) else None for r in rows]
        known = sorted(v for v in vals if v is not None)
        if not known:
            continue
        t = [None if v is None else math.log1p(max(v, 0.0)) for v in vals]
        kt = sorted(x for x in t if x is not None)
        m = kt[len(kt) // 2]
        dev = sorted(abs(x - m) for x in kt)
        mad = dev[len(dev) // 2]
        if mad < 1e-9:
            # fall back to mean absolute deviation
            mad = sum(dev) / len(dev)
        if mad < 1e-9:
            continue
        cols.append((t, m, mad))
    scores = []
    for n in range(len(rows)):
        s = 0.0
        for t, m, mad in cols:
            x = t[n]
            if x is None:
                continue
            z = abs(x - m) / mad
            s += min(z, 20.0) ** 2
        scores.append((s, n))
    scores.sort(key=lambda p: (-p[0], p[1]))
    return scores[:k]


def main():
    header, rows = load(sys.argv[1])
    top = strangest(header, rows)
    print("Methods that look least like the rest of the codebase "
          "(largest combined robust deviation across all metrics; "
          "unusual profiles can hint at generated code):")
    for s, n in top:
        print(f"row {n}: strangeness {s:.1f}")
    print("RESULT " + json.dumps({"strange": [n for _, n in top]}))


if __name__ == "__main__":
    main()
