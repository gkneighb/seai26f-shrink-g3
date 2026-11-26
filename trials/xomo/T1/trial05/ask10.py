import csv
import json
import math
import random
import sys

EPS = 0.05


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def goal_columns(header):
    return [i for i, h in enumerate(header) if h.endswith("-") and not h[:-1].endswith("X")]


def build(header, rows, subset):
    gi = goal_columns(header)
    data = {}
    for n, r in enumerate(rows):
        if subset is not None and n not in subset:
            continue
        try:
            vals = [float(r[i]) for i in gi]
        except (ValueError, IndexError):
            continue
        data[n] = vals
    return gi, data


def make_scorer(data, k):
    los = [min(v[j] for v in data.values()) for j in range(k)]
    his = [max(v[j] for v in data.values()) for j in range(k)]

    def score(n):
        v = data[n]
        s = 0.0
        for j in range(k):
            span = his[j] - los[j]
            x = (v[j] - los[j]) / span if span > 0 else 0.0
            s += x * x
        return math.sqrt(s / k)
    return score


def rank_groups(vals):
    order = sorted(vals, key=lambda k: vals[k])
    ranks = {}
    r = -1
    start = None
    for name in order:
        if start is None or vals[name] - start > EPS:
            r += 1
            start = vals[name]
        ranks[name] = r
    return ranks


def main():
    path = sys.argv[1]
    subset = None
    if len(sys.argv) > 2:
        subset = set(int(a) for a in sys.argv[2:])
    header, rows = load(path)
    gi, data = build(header, rows, subset)
    ids = sorted(data)
    score = make_scorer(data, len(gi))
    rng = random.Random(1)
    m = min(12, len(ids))

    # picker: look at goals of at most 12 rows, take the best seen
    looked = rng.sample(ids, m)
    pick = min(looked, key=score)

    # random: a separate set of 12 random rows, best of them
    rnd = rng.sample(ids, m)
    rnd_pick = min(rnd, key=score)

    best = min(ids, key=score)

    vals = {"picker": score(pick), "random": score(rnd_pick), "best": score(best)}
    ranks = rank_groups(vals)

    print("Goals (all minimised): " + ", ".join(header[i] for i in gi))
    print("Score = normalised distance to the ideal point (0 best, 1 worst).")
    print(f"Rows considered: {len(ids)}; rows looked at by picker: {m}")
    print(f"Picker chose row {pick}: score {vals['picker']:.3f}, goals {data[pick]}")
    print(f"Best of 12 random rows (row {rnd_pick}): score {vals['random']:.3f}, goals {data[rnd_pick]}")
    print(f"True best row {best}: score {vals['best']:.3f}, goals {data[best]}")
    print(f"Scores within {EPS} are treated as indistinguishable (shared rank).")
    print("Ranks (0 best): " + ", ".join(f"{k}={v}" for k, v in ranks.items()))
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
