import sys
import json

from ask1 import load, score_rows
from ask2 import feature_indices, build_ranges, distance


def choose(path, budget=12, init=4, k=3):
    header, data = load(path)
    n = len(data)
    budget = min(budget, n)
    feats = feature_indices(header)
    ranges = build_ranges(header, data, feats)
    cache = {}

    def dist(a, b):
        key = (a, b) if a < b else (b, a)
        if key not in cache:
            cache[key] = distance(header, data[a], data[b], feats, ranges)
        return cache[key]

    if n == 0:
        return header, data, [], []

    # start from the most central row (features only, no goals needed)
    start = min(range(n), key=lambda r: sum(dist(r, o) for o in range(n)))
    labelled = [start]
    # farthest-point spread for diversity
    while len(labelled) < min(init, budget):
        nxt = max((r for r in range(n) if r not in labelled),
                  key=lambda r: min(dist(r, l) for l in labelled))
        labelled.append(nxt)

    while len(labelled) < budget:
        scored, _ = score_rows(header, data, labelled)
        sc = {r: d for d, r in scored}
        known = [l for l in labelled if l in sc]
        best, bestv = None, None
        for r in range(n):
            if r in labelled:
                continue
            if known:
                near = sorted((dist(r, l), l) for l in known)[:k]
                ws = [1.0 / (d + 1e-6) for d, _ in near]
                pred = sum(w * sc[l] for w, (_, l) in zip(ws, near)) / sum(ws)
            else:
                pred = 0.5
            explore = min(dist(r, l) for l in labelled)
            v = pred - 0.3 * explore
            if bestv is None or v < bestv:
                best, bestv = r, v
        if best is None:
            break
        labelled.append(best)

    scored, _ = score_rows(header, data, labelled)
    ranked = [r for _, r in scored]
    rest = [r for r in labelled if r not in ranked]
    picks = ranked + rest
    return header, data, labelled, picks, dict((r, d) for d, r in scored)


def main():
    header, data, labelled, picks, sc = choose(sys.argv[1])
    print("Send these rows for full cost review (best first, ranked by distance to ideal among reviewed rows):")
    for r in picks:
        d = sc.get(r)
        print(f"row {r}" + (f": distance={d:.4f}" if d is not None else ""))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
