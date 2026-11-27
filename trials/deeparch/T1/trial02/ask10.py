import csv
import json
import random
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def parse_goal(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def dense_ranks(vals):
    distinct = sorted(set(vals.values()))
    return {k: distinct.index(v) for k, v in vals.items()}


def picker(cands, goals, feats, budget=12, seed=1):
    rng = random.Random(seed)
    cands = list(cands)
    explore = min(8, budget, len(cands))
    seen = rng.sample(cands, explore)
    seen_set = set(seen)
    best = min(seen, key=lambda i: goals[i])
    rest = [i for i in cands if i not in seen_set]
    rest.sort(key=lambda i: sum(a != b for a, b in zip(feats[i], feats[best])))
    seen += rest[:budget - len(seen)]
    pick = min(seen, key=lambda i: (goals[i], i))
    return pick, seen


def main():
    path = sys.argv[1]
    header, rows = load(path)
    gi = header.index("Aws-theano-")
    keep = [j for j, h in enumerate(header)
            if j != gi and not h.endswith("X")]
    goals, feats = {}, {}
    for i, r in enumerate(rows):
        if len(r) <= gi:
            continue
        g = parse_goal(r[gi])
        if g is None:
            continue
        goals[i] = g
        feats[i] = [r[j] for j in keep if j < len(r)]
    cands = sorted(goals)
    if len(sys.argv) > 2:
        sub = set()
        for a in sys.argv[2:]:
            try:
                sub.add(int(a))
            except ValueError:
                pass
        c2 = [i for i in cands if i in sub]
        if c2:
            cands = c2
    if not cands:
        print("No usable rows.")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": -1}))
        return

    pick, seen = picker(cands, goals, feats)
    rrng = random.Random(12345)
    rnd = rrng.sample(cands, min(12, len(cands)))
    rnd_best = min(rnd, key=lambda i: (goals[i], i))
    best = min(cands, key=lambda i: (goals[i], i))

    vals = {"picker": goals[pick], "random": goals[rnd_best], "best": goals[best]}
    ranks = dense_ranks(vals)

    print("Rows considered: %d" % len(cands))
    print("Picker (12 evaluated rows): chose row %d, bill %.6g" % (pick, goals[pick]))
    print("Random 12 configs: best row %d, bill %.6g" % (rnd_best, goals[rnd_best]))
    print("Cheapest config in data: row %d, bill %.6g" % (best, goals[best]))
    gap = goals[pick] - goals[best]
    print("Picker is %.6g above the cheapest ever seen; random is %.6g above."
          % (gap, goals[rnd_best] - goals[best]))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
