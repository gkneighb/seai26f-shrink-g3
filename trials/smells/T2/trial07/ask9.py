import sys
import json

from ask1 import load, GOALS
from ask2 import to_num, is_missing


def median(v):
    s = sorted(v)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else (s[m - 1] + s[m]) / 2


def find_strange(path, top=5):
    header, rows = load(path)
    fidx = [i for i, h in enumerate(header)
            if h and h[0].isupper() and not h.endswith("X")
            and not h.endswith("+") and not h.endswith("-") and h not in GOALS]
    n = len(rows)
    scores = [0.0] * n
    parts = [[] for _ in range(n)]
    for j in fidx:
        vals = []
        for r in rows:
            v = None
            if j < len(r) and not is_missing(r[j]):
                v = to_num(r[j])
            vals.append(v)
        known = [v for v in vals if v is not None]
        if len(known) < 3:
            continue
        med = median(known)
        mad = median([abs(v - med) for v in known]) * 1.4826
        if mad <= 0:
            meanabs = sum(abs(v - med) for v in known) / len(known)
            mad = meanabs * 1.25
        if mad <= 0:
            continue
        for k, v in enumerate(vals):
            if v is None:
                continue
            z = abs(v - med) / mad
            s = __import__("math").log1p(z)
            scores[k] += s
            parts[k].append((s, header[j], v))
    order = sorted(range(n), key=lambda k: (-scores[k], k))
    best = order[:top]
    print("Methods that look least like the rest of the codebase "
          "(robust deviation across all metrics; goals ignored):")
    for k in best:
        p = sorted(parts[k], reverse=True)[:4]
        info = ", ".join("%s=%s" % (h, fmt(v)) for _, h, v in p)
        print("row %d: strangeness=%.2f (%s)" % (k, scores[k], info))
    print("Extreme size/complexity values with unusual shapes (very large, "
          "flat, or machine-like metrics) can hint at generated code, "
          "but the data alone cannot confirm it.")
    return best


def fmt(v):
    return int(v) if float(v).is_integer() else round(v, 4)


def main():
    if len(sys.argv) < 2:
        print("usage: script <csv> [row numbers]")
        return
    best = find_strange(sys.argv[1])
    print("RESULT " + json.dumps({"strange": best}))


if __name__ == "__main__":
    main()
