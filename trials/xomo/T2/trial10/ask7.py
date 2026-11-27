import sys
import json

from ask1 import load, score_rows
from ask2 import feature_columns, build_ranges, distance


def choose(path, budget=12, init=4, k=3):
    header, data = load(path)
    n = len(data)
    if n == 0:
        return [], []
    feats = feature_columns(header)
    ranges = build_ranges(header, data, feats, list(range(n)))
    cache = {}

    def d(a, b):
        key = (a, b) if a < b else (b, a)
        if key not in cache:
            cache[key] = distance(header, data[a], data[b], feats, ranges)
        return cache[key]

    budget = min(budget, n)
    labelled = [0]
    # farthest-point seeding for diversity (uses features only)
    while len(labelled) < min(init, budget):
        best, bd = None, -1.0
        for r in range(n):
            if r in labelled:
                continue
            m = min(d(r, t) for t in labelled)
            if m > bd:
                best, bd = r, m
        labelled.append(best)
    # active selection: label the row predicted best
    while len(labelled) < budget:
        _, scores = score_rows(header, data, labelled)
        bestr, bp = None, None
        for r in range(n):
            if r in labelled:
                continue
            nn = sorted((d(r, t), t) for t in labelled)[:k]
            w = [1.0 / (x + 1e-6) for x, _ in nn]
            pred = sum(wi * scores[t] for wi, (_, t) in zip(w, nn)) / sum(w)
            if bp is None or pred < bp:
                bestr, bp = r, pred
        labelled.append(bestr)
    _, scores = score_rows(header, data, labelled)
    picks = sorted(labelled, key=lambda r: (scores[r], r))
    return labelled, picks


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    labelled, picks = choose(sys.argv[1])
    print("Recommended plans to send for full review (best first by early evidence):")
    print(", ".join(map(str, picks)))
    print("Chosen by a few diverse probes, then repeatedly examining the plan whose")
    print("nearest already-examined neighbours looked closest to the ideal.")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
