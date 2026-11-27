import sys
import json

from ask1 import load, goal_columns, to_num


def is_ignored(h):
    return bool(h) and h[-1] == "X"


def is_numeric(h):
    return bool(h) and h[0].isupper()


def feature_columns(header):
    gset = set(goal_columns(header))
    return [i for i, h in enumerate(header) if i not in gset and not is_ignored(h)]


def cell(row, i):
    return row[i] if i < len(row) else "?"


def build_ranges(header, data, feats, train):
    ranges = {}
    for i in feats:
        if is_numeric(header[i]):
            vals = [to_num(cell(data[r], i)) for r in train]
            vals = [v for v in vals if v is not None]
            if vals:
                ranges[i] = (min(vals), max(vals))
            else:
                ranges[i] = (0.0, 1.0)
    return ranges


def distance(header, a, b, feats, ranges):
    total = 0.0
    n = 0
    for i in feats:
        x, y = cell(a, i), cell(b, i)
        if x in ("?", "") or y in ("?", ""):
            total += 1.0
            n += 1
            continue
        if is_numeric(header[i]):
            fx, fy = to_num(x), to_num(y)
            if fx is None or fy is None:
                d = 1.0
            else:
                lo, hi = ranges[i]
                rng = hi - lo
                d = abs(fx - fy) / rng if rng > 0 else 0.0
        else:
            d = 0.0 if x == y else 1.0
        total += d * d
        n += 1
    return (total / n) ** 0.5 if n else 0.0


def guess(header, data, k=5):
    gcols = goal_columns(header)
    feats = feature_columns(header)
    unknown, train = [], []
    for r, row in enumerate(data):
        vals = [to_num(cell(row, i)) for i in gcols]
        if all(v is None for v in vals):
            unknown.append(r)
        else:
            train.append(r)
    ranges = build_ranges(header, data, feats, train)
    out = {}
    for r in unknown:
        dists = sorted(
            (distance(header, data[r], data[t], feats, ranges), t) for t in train
        )
        g = {}
        for gi in gcols:
            picked = []
            for d, t in dists:
                v = to_num(cell(data[t], gi))
                if v is not None:
                    picked.append((d, v))
                if len(picked) >= k:
                    break
            if picked:
                w = [1.0 / (d + 1e-6) for d, _ in picked]
                val = sum(wi * v for wi, (_, v) in zip(w, picked)) / sum(w)
            else:
                val = 0.0
            g[header[gi]] = round(val, 4)
        out[str(r)] = g
    return out


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, data = load(sys.argv[1])
    guesses = guess(header, data)
    print("Guessed goals for uncosted plans (weighted nearest neighbours")
    print("among already-costed plans):")
    for r, g in guesses.items():
        print(f"row {r}: " + ", ".join(f"{k}={v}" for k, v in g.items()))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
