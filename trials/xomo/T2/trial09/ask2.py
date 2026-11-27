import sys
import json

from ask1 import load, goal_indexes


def num(v):
    try:
        return float(v.strip())
    except (ValueError, AttributeError):
        return None


def feature_indexes(header, gi):
    return [i for i, h in enumerate(header)
            if i not in gi and not h.endswith("X") and not h.endswith("+")]


def is_missing(v):
    return v is None or v.strip() in ("?", "")


def build(header, rows, gi):
    train = {}
    for n, r in enumerate(rows):
        vals = [num(r[i]) if i < len(r) else None for i in gi]
        if all(v is not None for v in vals):
            train[n] = vals
    return train


def col_ranges(rows, fi, header):
    rng = {}
    for i in fi:
        if header[i][:1].isupper():
            xs = [num(r[i]) for r in rows if i < len(r) and num(r[i]) is not None]
            if xs:
                rng[i] = (min(xs), max(xs))
    return rng


def dist(a, b, fi, header, rng):
    tot = 0.0
    cnt = 0
    for i in fi:
        x = a[i] if i < len(a) else "?"
        y = b[i] if i < len(b) else "?"
        if header[i][:1].isupper():
            if i not in rng:
                continue
            p, q = num(x), num(y)
            if p is None or q is None:
                d = 1.0
            else:
                lo, hi = rng[i]
                d = abs(p - q) / (hi - lo) if hi > lo else 0.0
        else:
            if is_missing(x) or is_missing(y):
                d = 1.0
            else:
                d = 0.0 if x.strip() == y.strip() else 1.0
        tot += d * d
        cnt += 1
    return (tot / cnt) ** 0.5 if cnt else 1.0


def guess(header, rows, targets, k=5):
    gi = goal_indexes(header)
    fi = feature_indexes(header, gi)
    train = build(header, rows, gi)
    rng = col_ranges(rows, fi, header)
    out = {}
    for t in targets:
        cands = []
        for n, vals in train.items():
            if n == t:
                continue
            cands.append((dist(rows[t], rows[n], fi, header, rng), n))
        cands.sort()
        near = cands[:k]
        g = {}
        if near:
            ws = [1.0 / (d + 1e-3) for d, _ in near]
            sw = sum(ws)
            for j, i in enumerate(gi):
                g[header[i]] = round(
                    sum(w * train[n][j] for w, (_, n) in zip(ws, near)) / sw, 4)
        else:
            for i in gi:
                g[header[i]] = 0
        out[str(t)] = g
    return out


def find_targets(header, rows, args):
    gi = goal_indexes(header)
    if args:
        try:
            return [a for a in (int(x) for x in args) if 0 <= a < len(rows)]
        except ValueError:
            pass
    t = []
    for n, r in enumerate(rows):
        if gi and all(i < len(r) and r[i].strip() == "?" for i in gi):
            t.append(n)
    return t


def main():
    header, rows = load(sys.argv[1])
    targets = find_targets(header, rows, sys.argv[2:])
    guesses = guess(header, rows, targets)
    print("Guesses for unestimated plans (distance-weighted average of the 5 most similar costed plans):")
    for n, g in guesses.items():
        print("row %s: %s" % (n, ", ".join("%s=%g" % (k, v) for k, v in g.items())))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
