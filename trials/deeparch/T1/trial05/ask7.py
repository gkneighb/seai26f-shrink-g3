import csv
import json
import math
import random
import sys


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def parse_goal(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def choose(header, rows):
    gi = len(header) - 1
    feats = [i for i, h in enumerate(header[:gi]) if not h.endswith("X")]
    n = len(rows)
    valid = [i for i in range(n) if parse_goal(rows[i][gi]) is not None]
    rng = random.Random(1)
    budget = min(12, len(valid))
    labelled = {}

    def look(i):
        labelled[i] = parse_goal(rows[i][gi])

    init = rng.sample(valid, min(5, budget))
    for i in init:
        look(i)

    while len(labelled) < budget:
        ys = list(labelled.values())
        g = sum(ys) / len(ys)
        sd = math.sqrt(sum((y - g) ** 2 for y in ys) / len(ys)) or 1.0
        stats = {}
        for i, y in labelled.items():
            for f in feats:
                s = stats.setdefault((f, rows[i][f]), [0, 0.0])
                s[0] += 1
                s[1] += y - g
        best, bs = None, None
        for i in valid:
            if i in labelled:
                continue
            pred = g
            unc = 0.0
            for f in feats:
                s = stats.get((f, rows[i][f]))
                if s:
                    pred += (s[1] / (s[0] + 1.0)) / 1.0
                    unc += 1.0 / (s[0] + 1.0)
                else:
                    unc += 1.0
            unc /= max(1, len(feats))
            score = pred - 0.5 * sd * unc
            if bs is None or score < bs:
                best, bs = i, score
        if best is None:
            break
        look(best)

    picks = sorted(labelled, key=lambda i: labelled[i])
    return labelled, picks


def main():
    header, rows = load(sys.argv[1])
    labelled, picks = choose(header, rows)
    print("Recommended twelve runs (cheapest known first), goal = %s:" % header[-1])
    for i in picks:
        print("  row %d: %s" % (i, labelled[i]))
    if picks:
        print("Cheapest found: row %d with bill %s" % (picks[0], labelled[picks[0]]))
    print("RESULT " + json.dumps({"labelled": sorted(labelled), "picks": picks}))


if __name__ == "__main__":
    main()
