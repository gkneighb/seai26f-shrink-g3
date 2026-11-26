import sys, json
from ezr import csv


def load(path):
    rows = list(csv(path))
    return rows[0], rows[1:]


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def build(names, rows, skip):
    goals = [i for i, n in enumerate(names) if n.endswith(("+", "-"))]
    xs = [i for i, n in enumerate(names)
          if i not in goals and not n.endswith("X")]
    train = [r for j, r in enumerate(rows)
             if j not in skip and all(r[g] != "?" for g in goals)]
    rng = {}
    for i in xs:
        vals = [r[i] for r in train if is_num(r[i])]
        rng[i] = (min(vals), max(vals)) if vals else (0, 0)
    return goals, xs, train, rng


def dist(a, b, xs, rng):
    d = 0.0
    for i in xs:
        p, q = a[i], b[i]
        if p == "?" or q == "?":
            d += 1
        elif is_num(p) and is_num(q):
            lo, hi = rng[i]
            w = (hi - lo) or 1
            d += ((p - q) / w) ** 2
        else:
            d += 0 if p == q else 1
    return d ** 0.5


def guess(row, goal, xs, train, rng, k=5):
    pool = [r for r in train if is_num(r[goal])]
    if not pool:
        return 0
    near = sorted(pool, key=lambda r: dist(row, r, xs, rng))[:k]
    ws = [1.0 / (dist(row, r, xs, rng) + 1e-3) for r in near]
    return sum(w * r[goal] for w, r in zip(ws, near)) / sum(ws)


def main(argv):
    names, rows = load(argv[0])
    goals = [i for i, n in enumerate(names) if n.endswith(("+", "-"))]
    if len(argv) > 1:
        targets = [int(a) for a in argv[1:]]
    else:
        targets = [j for j, r in enumerate(rows)
                   if goals and all(r[g] == "?" for g in goals)]
    g, xs, train, rng = build(names, rows, set(targets))
    out = {}
    for j in targets:
        out[str(j)] = {names[c]: round(guess(rows[j], c, xs, train, rng), 4)
                       for c in g}
        print("row %d: estimated %s" % (j, out[str(j)]))
    print("RESULT " + json.dumps({"guesses": out}))


if __name__ == "__main__":
    main(sys.argv[1:])
