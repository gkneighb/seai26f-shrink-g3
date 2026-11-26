import csv
import json
import math
import random
import sys


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def to_num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def goal_columns(header):
    return [i for i, h in enumerate(header) if h.endswith("-")]


def build(header, rows, subset=None):
    gcols = goal_columns(header)
    items = []
    for n, r in enumerate(rows):
        if subset is not None and n not in subset:
            continue
        if len(r) < len(header):
            continue
        g = [to_num(r[i]) for i in gcols]
        if any(v is None for v in g):
            continue
        items.append((n, g))
    return gcols, items


def make_scorer(items):
    k = len(items[0][1])
    lo = [min(g[j] for _, g in items) for j in range(k)]
    hi = [max(g[j] for _, g in items) for j in range(k)]

    def score(g):
        s = 0.0
        for j in range(k):
            span = hi[j] - lo[j]
            v = (g[j] - lo[j]) / span if span > 0 else 0.0
            s += v * v
        return math.sqrt(s / k)
    return score


def proxy(header, row):
    # Prior guess from inputs only: small KLOC tends to mean less effort/defects.
    for i, h in enumerate(header):
        if h == "KLOC":
            v = to_num(row[i])
            if v is not None:
                return v
    return 0.0


def pick(header, rows, items, score, rng, budget=12):
    ids = [n for n, _ in items]
    by_proxy = sorted(ids, key=lambda n: proxy(header, rows[n]))
    chosen = by_proxy[:8]
    rest = [n for n in ids if n not in set(chosen)]
    rng.shuffle(rest)
    chosen += rest[:budget - len(chosen)]
    gmap = dict(items)
    best = min(chosen, key=lambda n: score(gmap[n]))
    return best, chosen


def dense_ranks(scores, tol=0.005):
    order = sorted(scores, key=lambda k: scores[k])
    ranks = {}
    rank = -1
    leader = None
    for k in order:
        if leader is None or scores[k] - leader > tol:
            rank += 1
            leader = scores[k]
        ranks[k] = rank
    return ranks


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass
    gcols, items = build(header, rows, subset)
    if not items:
        print("no usable rows")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": -1}))
        return
    score = make_scorer(items)
    gmap = dict(items)
    rng = random.Random(1)

    p, looked = pick(header, rows, items, score, rng)
    ids = [n for n, _ in items]
    rand_ids = rng.sample(ids, min(12, len(ids)))
    r = min(rand_ids, key=lambda n: score(gmap[n]))
    b = min(ids, key=lambda n: score(gmap[n]))

    scores = {"picker": score(gmap[p]), "random": score(gmap[r]), "best": score(gmap[b])}
    ranks = dense_ranks(scores)

    names = [header[i] for i in gcols]
    print("Goals (all minimised): " + ", ".join(names))
    print("Score = distance from ideal (0 best, 1 worst) over goals normalised across %d rows." % len(items))
    for label, n in (("picker", p), ("random(12)", r), ("best in set", b)):
        key = label.split("(")[0].split(" ")[0]
        vals = ", ".join("%s=%.4g" % (nm, v) for nm, v in zip(names, gmap[n]))
        print("%-12s row %-5d score %.4f rank %d  %s" % (label, n, scores[key], ranks[key], vals))
    print("Picker examined %d rows: %s" % (len(looked), sorted(looked)))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": p}))


if __name__ == "__main__":
    main()
