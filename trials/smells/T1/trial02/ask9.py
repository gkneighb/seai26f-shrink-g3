import csv
import json
import math
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def to_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    if math.isnan(v):
        return None
    return v


def feature_columns(header):
    cols = []
    for i, name in enumerate(header):
        if name.endswith("+") or name.endswith("-") or name.endswith("X"):
            continue
        if name[:1].isupper():
            cols.append(i)
    return cols


def tf(v):
    return math.copysign(math.log1p(abs(v)), v)


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else (s[m - 1] + s[m]) / 2


def score_rows(header, rows):
    cols = feature_columns(header)
    n = len(rows)
    scores = [0.0] * n
    contrib = [dict() for _ in range(n)]
    used = 0
    for c in cols:
        vals = []
        for r in rows:
            v = to_num(r[c]) if c < len(r) else None
            vals.append(None if v is None else tf(v))
        present = [v for v in vals if v is not None]
        if len(present) < 2:
            continue
        med = median(present)
        dev = [abs(v - med) for v in present]
        scale = median(dev) * 1.4826
        if scale == 0:
            scale = sum(dev) / len(dev)
        if scale == 0:
            continue
        used += 1
        for i, v in enumerate(vals):
            if v is None:
                continue
            z = min(abs(v - med) / scale, 10.0)
            scores[i] += z
            contrib[i][header[c]] = z
    if used:
        scores = [s / used for s in scores]
    return scores, contrib


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    scores, contrib = score_rows(header, rows)
    order = sorted(range(len(rows)), key=lambda i: (-scores[i], i))
    top = order[:5]
    print("Strangest methods (robust z-score outlier ranking over log-scaled "
          "metrics; goals excluded):")
    for rank, i in enumerate(top, 1):
        best = sorted(contrib[i].items(), key=lambda kv: -kv[1])[:4]
        desc = ", ".join("%s(z=%.1f)" % kv for kv in best)
        print("%d. row %d score=%.3f  most unusual: %s" % (rank, i, scores[i], desc))
    print("Very large, complex, heavily coupled methods in this list may be "
          "generated code or God-method style code; review them manually.")
    extra = []
    for a in sys.argv[2:]:
        try:
            k = int(a)
        except ValueError:
            continue
        if 0 <= k < len(rows):
            extra.append(k)
    for k in extra:
        print("requested row %d: score=%.3f, rank=%d" % (k, scores[k], order.index(k) + 1))
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
