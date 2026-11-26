import json
import sys
import math
import statistics

from ask1 import load

GOAL = "Aws-theano-"


def to_float(s):
    try:
        v = float(s.strip())
        if math.isnan(v):
            return None
        return v
    except (ValueError, AttributeError):
        return None


def build_model(header, rows, gi):
    feats = [j for j, h in enumerate(header) if j != gi and not h.endswith("X")]
    train = []
    targets = []
    for i, r in enumerate(rows):
        s = r[gi].strip() if gi < len(r) else "?"
        v = to_float(s) if s not in ("?", "") else None
        if v is None:
            targets.append(i)
        else:
            train.append((i, v))
    ranges = {}
    for j in feats:
        nums = [to_float(rows[i][j]) for i, _ in train if j < len(rows[i])]
        nums = [x for x in nums if x is not None]
        if nums and max(nums) > min(nums):
            ranges[j] = (min(nums), max(nums) - min(nums))
        else:
            ranges[j] = None
    return feats, train, targets, ranges


def dist(a, b, feats, ranges):
    d = 0.0
    for j in feats:
        x = a[j].strip() if j < len(a) else "?"
        y = b[j].strip() if j < len(b) else "?"
        if x in ("?", "") or y in ("?", ""):
            d += 0.25
            continue
        fx, fy = to_float(x), to_float(y)
        if fx is not None and fy is not None:
            rg = ranges.get(j)
            if rg:
                t = (fx - fy) / rg[1]
                d += t * t
            elif fx != fy:
                d += 1.0
        elif x != y:
            d += 1.0
    return math.sqrt(d)


def predict(row, rows, train, feats, ranges, k=5):
    ds = sorted((dist(row, rows[i], feats, ranges), v) for i, v in train)[:k]
    num = den = 0.0
    for d, v in ds:
        w = 1.0 / (d + 1e-3)
        num += w * v
        den += w
    return num / den


def main(argv):
    header, rows = load(argv[1])
    gi = header.index(GOAL)
    feats, train, targets, ranges = build_model(header, rows, gi)
    guesses = {}
    if not train:
        print("No known bills to learn from.")
    else:
        fallback = statistics.median(v for _, v in train)
        for i in targets:
            try:
                g = predict(rows[i], rows, train, feats, ranges)
            except Exception:
                g = fallback
            guesses[str(i)] = {GOAL: g}
            print(f"row {i}: guessed bill {g:.6g}")
    if not targets:
        print("No rows need guessing.")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv)
