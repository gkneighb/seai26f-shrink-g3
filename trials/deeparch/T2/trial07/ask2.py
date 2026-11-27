import sys
import json
import math

from ask1 import load, to_num

GOAL = "Aws-theano-"


def build(path):
    header, rows = load(path)
    gi = header.index(GOAL)
    fidx = [i for i, h in enumerate(header) if i != gi and not h.endswith("X")]
    return header, rows, gi, fidx


def feature_stats(rows, fidx):
    stats = {}
    for j in fidx:
        vals = sorted(v for v in (to_num(r[j]) if j < len(r) else None for r in rows) if v is not None)
        if not vals:
            stats[j] = (0.0, 1.0, 0.0)
            continue
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        sd = math.sqrt(var) or 1.0
        stats[j] = (mean, sd, vals[len(vals) // 2])
    return stats


def vectorize(r, fidx, stats):
    out = []
    for j in fidx:
        v = to_num(r[j]) if j < len(r) else None
        mean, sd, med = stats[j]
        if v is None:
            v = med
        out.append((v - mean) / sd)
    return out


def predict(train, vec, k=5):
    if not train:
        return float("nan")
    ds = []
    for x, y in train:
        d = math.sqrt(sum((a - b) ** 2 for a, b in zip(x, vec)))
        ds.append((d, y))
    ds.sort(key=lambda t: t[0])
    near = ds[:k]
    num = den = 0.0
    for d, y in near:
        w = 1.0 / (d + 1e-6)
        num += w * y
        den += w
    return num / den


def guess(path, extra=None):
    header, rows, gi, fidx = build(path)
    stats = feature_stats(rows, fidx)
    train = []
    targets = []
    for i, r in enumerate(rows):
        y = to_num(r[gi]) if gi < len(r) else None
        if y is None:
            targets.append(i)
        else:
            train.append((vectorize(r, fidx, stats), y))
    if extra:
        for i in extra:
            if 0 <= i < len(rows) and i not in targets:
                targets.append(i)
    guesses = {}
    for i in targets:
        p = predict(train, vectorize(rows[i], fidx, stats))
        if p != p:
            continue
        guesses[str(i)] = {GOAL: p}
    print(f"Training rows: {len(train)}; rows to guess: {len(targets)}")
    for i, g in guesses.items():
        print(f"  row {i}: predicted bill {g[GOAL]:.4f}")
    return guesses


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    extra = []
    for a in sys.argv[2:]:
        try:
            extra.append(int(a))
        except ValueError:
            pass
    g = guess(sys.argv[1], extra)
    print("RESULT " + json.dumps({"guesses": g}))


if __name__ == "__main__":
    main()
