import csv
import json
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
        return float(s)
    except ValueError:
        return None


def median(v):
    v = sorted(v)
    n = len(v)
    if n == 0:
        return 0.0
    m = n // 2
    return v[m] if n % 2 else (v[m - 1] + v[m]) / 2


def feature_columns(header):
    cols = []
    for i, h in enumerate(header):
        if not h or not h[0].isupper():
            continue
        if h.endswith("X") or h.endswith("+") or h.endswith("-"):
            continue
        cols.append(i)
    return cols


def scores(header, rows):
    cols = feature_columns(header)
    n = len(rows)
    z = [[0.0] * len(cols) for _ in range(n)]
    for j, c in enumerate(cols):
        vals = [to_num(r[c]) if c < len(r) else None for r in rows]
        present = [v for v in vals if v is not None]
        if not present:
            continue
        med = median(present)
        mad = median([abs(v - med) for v in present]) * 1.4826
        if mad == 0:
            mean = sum(present) / len(present)
            mad = sum(abs(v - mean) for v in present) / len(present) * 1.2533
        if mad == 0:
            mad = 1.0
            # constant column: any deviation is notable
        for i, v in enumerate(vals):
            if v is not None:
                z[i][j] = min(abs(v - med) / mad, 50.0)
    result = []
    for i in range(n):
        s = sum(x * x for x in z[i]) / max(len(cols), 1)
        result.append(s ** 0.5)
    return result, z, cols


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    sc, z, cols = scores(header, rows)
    order = sorted(range(len(rows)), key=lambda i: -sc[i])
    top = order[:5]
    print("Strangest methods (robust distance from the typical method, "
          "median/MAD per metric; goal columns excluded):")
    for i in top:
        dev = sorted(range(len(cols)), key=lambda j: -z[i][j])[:4]
        desc = ", ".join("%s=%s" % (header[cols[j]], rows[i][cols[j]]) for j in dev)
        print("row %d score %.2f; most unusual: %s" % (i, sc[i], desc))
    extra = []
    for a in sys.argv[2:]:
        try:
            k = int(a)
        except ValueError:
            continue
        if 0 <= k < len(rows):
            extra.append(k)
    for k in extra:
        print("row %d score %.2f (rank %d of %d)" % (k, sc[k], order.index(k) + 1, len(rows)))
    print("Very large, deeply nested or extreme-metric methods at the top are "
          "candidates for generated code; check them manually.")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
