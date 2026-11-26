import csv
import sys
import json
import math


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def pick_columns(header):
    cols = []
    for i, h in enumerate(header):
        if h.endswith("X") or h.endswith("+") or h.endswith("-"):
            continue
        if h[:1].isupper():
            cols.append(i)
    return cols


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else (s[m - 1] + s[m]) / 2


def column_stats(vals):
    med = median(vals)
    mad = median([abs(v - med) for v in vals]) * 1.4826
    if mad < 1e-9:
        # fallback: mean absolute deviation, then std
        mad = sum(abs(v - med) for v in vals) / max(len(vals), 1)
        if mad < 1e-9:
            mad = 1.0
        else:
            mad *= 1.0
    return med, mad


def analyse(path, only=None):
    header, rows = load(path)
    cols = pick_columns(header)
    idx = list(range(len(rows))) if not only else [i for i in only if 0 <= i < len(rows)]
    data = {i: [num(rows[i][c]) if c < len(rows[i]) else None for c in cols] for i in idx}
    stats = []
    for j in range(len(cols)):
        vals = [data[i][j] for i in idx if data[i][j] is not None]
        stats.append(column_stats(vals) if vals else (0.0, 1.0))
    scores = {}
    detail = {}
    for i in idx:
        zs = []
        for j, v in enumerate(data[i]):
            if v is None:
                zs.append(0.0)
                continue
            med, sc = stats[j]
            z = abs(v - med) / sc
            zs.append(min(z, 50.0))
        # emphasise multiple unusual features: sum of log-damped z
        s = sum(math.log1p(z) ** 2 for z in zs)
        scores[i] = s
        detail[i] = sorted(((z, header[cols[j]]) for j, z in enumerate(zs)), reverse=True)[:3]
    ranked = sorted(idx, key=lambda i: (-scores[i], i))
    return ranked, scores, detail


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    only = None
    if len(sys.argv) > 2:
        try:
            only = [int(a) for a in sys.argv[2:]]
        except ValueError:
            only = None
    ranked, scores, detail = analyse(sys.argv[1], only)
    top = ranked[:5]
    print("Most unusual methods (robust per-column deviation from the median across all metrics):")
    for i in top:
        feats = ", ".join(f"{n} ({z:.1f} robust SDs)" for z, n in detail[i])
        print(f"row {i}: score {scores[i]:.1f}; most atypical: {feats}")
    print("Very large, deeply nested or extreme-metric methods like these are candidates for generated code; inspect them manually.")
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main()
