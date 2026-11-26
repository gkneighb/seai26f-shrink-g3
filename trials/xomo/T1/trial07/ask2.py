import csv
import json
import math
import sys


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if r]
    return header, data


def to_num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def roles(header):
    goals, feats = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append(i)
        else:
            feats.append(i)
    return goals, feats


def is_numeric_col(header, data, i):
    if not header[i][0].isupper():
        return False
    vals = [r[i] for r in data if i < len(r) and r[i] != "?"]
    return all(to_num(v) is not None for v in vals) and len(vals) > 0


def build(header, data):
    goals, feats = roles(header)
    feats = [i for i in feats if i < len(header)]
    numeric = {}
    ranges = {}
    for i in feats:
        numeric[i] = is_numeric_col(header, data, i)
        if numeric[i]:
            vs = [to_num(r[i]) for r in data if i < len(r) and to_num(r[i]) is not None]
            ranges[i] = (min(vs), max(vs))
    # drop non-numeric symbolic columns with unique values (labels) are kept as symbols; fine
    return goals, feats, numeric, ranges


def dist(a, b, feats, numeric, ranges):
    s = 0.0
    n = 0
    for i in feats:
        x = a[i] if i < len(a) else "?"
        y = b[i] if i < len(b) else "?"
        if x == "?" or y == "?":
            d = 1.0
        elif numeric[i]:
            lo, hi = ranges[i]
            span = hi - lo
            fx, fy = to_num(x), to_num(y)
            if span == 0 or fx is None or fy is None:
                d = 0.0
            else:
                d = abs(fx - fy) / span
        else:
            d = 0.0 if x == y else 1.0
        s += d * d
        n += 1
    return math.sqrt(s / n) if n else 0.0


def predict(idx, data, goals, feats, numeric, ranges, k=5):
    row = data[idx]
    out = {}
    cache = None
    for g in goals:
        cands = []
        for j, r in enumerate(data):
            if j == idx or g >= len(r) or to_num(r[g]) is None:
                continue
            cands.append((dist(row, r, feats, numeric, ranges), to_num(r[g])))
        cands.sort(key=lambda t: t[0])
        near = cands[:k]
        if not near:
            out[g] = 0.0
            continue
        w = [1.0 / (d + 1e-3) for d, _ in near]
        out[g] = sum(wi * v for wi, (_, v) in zip(w, near)) / sum(w)
    return out


def main():
    path = sys.argv[1]
    header, data = load(path)
    goals, feats, numeric, ranges = build(header, data)
    if len(sys.argv) > 2:
        targets = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    else:
        targets = [
            i for i, r in enumerate(data)
            if all(g < len(r) and r[g] == "?" for g in goals)
        ]
    guesses = {}
    for t in targets:
        if t < 0 or t >= len(data):
            continue
        p = predict(t, data, goals, feats, numeric, ranges)
        guesses[str(t)] = {header[g]: round(v, 4) for g, v in p.items()}
        print("Row %d estimate:" % t)
        for g, v in p.items():
            print("  %s = %.2f" % (header[g], v))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
