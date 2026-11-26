import sys
import csv
import json
import math


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def numeric_columns(header):
    cols = []
    for i, h in enumerate(header):
        if not h or h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            continue
        if h[0].isupper():
            cols.append(i)
    return cols


def tofloat(s):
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
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def signed_log(x):
    return math.copysign(math.log1p(abs(x)), x)


def score_rows(header, rows, idxs):
    cols = numeric_columns(header)
    data = {c: [] for c in cols}
    for ri in idxs:
        row = rows[ri]
        for c in cols:
            v = tofloat(row[c]) if c < len(row) else None
            data[c].append(None if v is None else signed_log(v))
    stats = {}
    for c in cols:
        vals = [v for v in data[c] if v is not None]
        if not vals:
            continue
        m = median(vals)
        mad = median([abs(v - m) for v in vals]) * 1.4826
        if mad < 1e-9:
            mean = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
            mad = sd if sd > 1e-9 else 0
            if mad == 0:
                continue
            # rare-value column: scale by std of mean-centred value
            m = m
        stats[c] = (m, mad)
    scores = []
    for k, ri in enumerate(idxs):
        total = 0.0
        contrib = []
        for c, (m, s) in stats.items():
            v = data[c][k]
            if v is None:
                continue
            z = min(abs(v - m) / s, 10.0)
            total += z * z
            contrib.append((z, header[c]))
        contrib.sort(reverse=True)
        scores.append((total / max(len(stats), 1), ri, contrib[:3]))
    scores.sort(key=lambda t: -t[0])
    return scores


def main():
    path = sys.argv[1]
    header, rows = load(path)
    if len(sys.argv) > 2:
        idxs = []
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    i = int(p)
                except ValueError:
                    continue
                if 0 <= i < len(rows):
                    idxs.append(i)
    else:
        idxs = list(range(len(rows)))
    scores = score_rows(header, rows, idxs)
    top = scores[:5]
    print("Strangest methods (robust outlier score over log-scaled code metrics;")
    print("high scores with extreme size/complexity/coupling can suggest generated code):")
    for sc, ri, contrib in top:
        why = ", ".join("%s (z=%.1f)" % (n, z) for z, n in contrib)
        print("row %d: score %.2f; most unusual: %s" % (ri, sc, why))
    print("RESULT " + json.dumps({"strange": [ri for _, ri, _ in top]}))


if __name__ == "__main__":
    main()
