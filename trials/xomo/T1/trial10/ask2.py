import csv
import json
import sys


def to_num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [[c.strip() for c in r] for r in rd if any(c.strip() for c in r)]
    return header, rows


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


def predict(header, rows, k=5):
    goals, feats = roles(header)
    is_num = {i: header[i][0].isupper() for i in feats}
    unknown = [r for r in rows if all(r[g] == "?" for g in goals)]
    train = [r for r in rows if r not in unknown]
    # ranges
    rng = {}
    for i in feats:
        if is_num[i]:
            vals = [to_num(r[i]) for r in rows if to_num(r[i]) is not None]
            if vals:
                rng[i] = (min(vals), max(vals))
    def dist(a, b):
        s, n = 0.0, 0
        for i in feats:
            x, y = a[i], b[i]
            if x == "?" or y == "?":
                continue
            if is_num[i] and i in rng:
                fx, fy = to_num(x), to_num(y)
                if fx is None or fy is None:
                    d = 0.0 if x == y else 1.0
                else:
                    lo, hi = rng[i]
                    d = abs(fx - fy) / (hi - lo) if hi > lo else 0.0
            else:
                d = 0.0 if x == y else 1.0
            s += d * d
            n += 1
        return (s / n) ** 0.5 if n else 1.0
    out = {}
    for idx, r in enumerate(rows):
        if r not in unknown:
            continue
        res = {}
        ds = sorted(((dist(r, t), t) for t in train), key=lambda p: p[0])
        for g in goals:
            cand = [(d, to_num(t[g])) for d, t in ds if to_num(t[g]) is not None][:k]
            if not cand:
                res[header[g]] = 0.0
                continue
            w = [1.0 / (d + 1e-6) for d, _ in cand]
            res[header[g]] = sum(wi * v for wi, (_, v) in zip(w, cand)) / sum(w)
        out[str(idx)] = res
    return out


def main():
    header, rows = load(sys.argv[1])
    guesses = predict(header, rows)
    only = None
    if len(sys.argv) > 2:
        only = set(a for a in sys.argv[2:])
    if only:
        guesses = {k: v for k, v in guesses.items() if k in only} or guesses
    for k, v in guesses.items():
        print("Row %s: %s" % (k, ", ".join("%s=%.2f" % (n, x) for n, x in v.items())))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
