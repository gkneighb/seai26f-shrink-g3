import sys
import json
import statistics

from ask1 import load, to_num

GOAL = "Aws-theano-"


def build(path):
    header, rows = load(path)
    header = [h.strip() for h in header]
    gi = header.index(GOAL)
    feats = [k for k in range(len(header)) if k != gi]
    return header, rows, gi, feats


def column_info(rows, feats):
    info = {}
    for k in feats:
        vals = [r[k].strip() for r in rows if k < len(r)]
        present = [v for v in vals if v not in ("?", "")]
        nums = [to_num(v) for v in present]
        if present and all(n is not None for n in nums):
            lo, hi = min(nums), max(nums)
            info[k] = ("num", lo, (hi - lo) or 1.0)
        else:
            info[k] = ("cat", None, None)
    return info


def dist(a, b, feats, info):
    d = 0.0
    for k in feats:
        x = a[k].strip() if k < len(a) else "?"
        y = b[k].strip() if k < len(b) else "?"
        if x in ("?", "") or y in ("?", ""):
            d += 0.25
            continue
        kind, lo, rng = info[k]
        if kind == "num":
            fx, fy = to_num(x), to_num(y)
            if fx is None or fy is None:
                d += 0.25
            else:
                d += ((fx - fy) / rng) ** 2
        else:
            d += 0.0 if x == y else 1.0
    return d ** 0.5


def predict(target, train, feats, info, fallback, k=5):
    if not train:
        return fallback
    ds = sorted((dist(target, r, feats, info), v) for r, v in train)
    near = ds[:k]
    wsum = 0.0
    tot = 0.0
    for d, v in near:
        w = 1.0 / (d + 1e-6)
        wsum += w
        tot += w * v
    return tot / wsum


def run(path, subset=None):
    header, rows, gi, feats = build(path)
    info = column_info(rows, feats)
    known = []
    missing = []
    for i, r in enumerate(rows):
        v = to_num(r[gi]) if gi < len(r) else None
        if v is None:
            missing.append(i)
        else:
            known.append((i, r, v))
    targets = missing
    if subset:
        targets = [i for i in sorted(subset) if 0 <= i < len(rows)]
    train_all = [(r, v) for i, r, v in known]
    fallback = statistics.median([v for _, v in train_all]) if train_all else 0.0
    guesses = {}
    for i in targets:
        train = [(r, v) for j, r, v in known if j != i]
        g = predict(rows[i], train, feats, info, fallback)
        guesses[str(i)] = {GOAL: g}
        print("Row %d: guessed training bill %.6g" % (i, g))
    if not guesses:
        print("No rows to guess.")
    print("RESULT " + json.dumps({"guesses": guesses}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass
    run(sys.argv[1], subset)


if __name__ == "__main__":
    main()
