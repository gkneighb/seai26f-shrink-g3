import sys
import json

from ask1 import load, goal_indexes, score_rows
from ask2 import feature_indexes, col_ranges, dist


def choose(header, rows, budget=12, seed_n=5, k=3):
    gi = goal_indexes(header)
    fi = feature_indexes(header, gi)
    rng = col_ranges(rows, fi, header)
    n = len(rows)
    labelled = []
    if n == 0:
        return [], []
    cache = {}

    def d(a, b):
        key = (a, b) if a < b else (b, a)
        if key not in cache:
            cache[key] = dist(rows[a], rows[b], fi, header, rng)
        return cache[key]

    # exploration: farthest-first on features only (no goals viewed)
    labelled.append(0)
    while len(labelled) < min(seed_n, n, budget):
        best, bd = None, -1
        for u in range(n):
            if u in labelled:
                continue
            m = min(d(u, l) for l in labelled)
            if m > bd:
                best, bd = u, m
        labelled.append(best)

    # exploitation: neighbour-predicted score from labelled rows
    while len(labelled) < min(budget, n):
        scored, _, _ = score_rows(header, rows, set(labelled))
        sc = {r: s for s, r in scored}
        if not sc:
            # no usable goals yet: keep exploring
            best, bd = None, -1
            for u in range(n):
                if u in labelled:
                    continue
                m = min(d(u, l) for l in labelled)
                if m > bd:
                    best, bd = u, m
            labelled.append(best)
            continue
        best, bp = None, None
        for u in range(n):
            if u in labelled:
                continue
            near = sorted((d(u, r), r) for r in sc)[:k]
            ws = [1.0 / (x + 1e-3) for x, _ in near]
            pred = sum(w * sc[r] for w, (_, r) in zip(ws, near)) / sum(ws)
            if bp is None or pred < bp:
                best, bp = u, pred
        labelled.append(best)

    scored, _, data = score_rows(header, rows, set(labelled))
    picks = [r for _, r in scored]
    return labelled, picks, scored, data, gi


def main():
    header, rows = load(sys.argv[1])
    labelled, picks, scored, data, gi = choose(header, rows)
    print("Reviewed %d plans, chosen by spreading over dissimilar plans first, "
          "then following the most promising neighbours." % len(labelled))
    print("Ranking of reviewed plans (score = distance to ideal, 0 is best):")
    for s, r in scored:
        vals = ", ".join("%s=%g" % (header[i], v) for i, v in zip(gi, data[r]))
        print("row %d: score %.3f; %s" % (r, s, vals))
    if picks:
        print("Best of the twelve: row %d" % picks[0])
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
