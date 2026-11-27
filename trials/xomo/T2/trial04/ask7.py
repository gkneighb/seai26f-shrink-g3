import json
import sys

from ask1 import load, goal_indices, rank
from ask2 import feature_indices, build_stats, dist

BUDGET = 12
INIT = 5


def choose(header, rows):
    n = len(rows)
    gi = goal_indices(header)
    feats = feature_indices(header, gi)
    stats = build_stats(header, rows, feats, list(range(n)))
    cache = {}

    def d(a, b):
        key = (a, b) if a < b else (b, a)
        if key not in cache:
            cache[key] = dist(header, rows[a], rows[b], feats, stats)
        return cache[key]

    labelled = []
    if n == 0:
        return labelled, []
    labelled.append(0)
    # farthest-first initial spread
    while len(labelled) < min(INIT, n, BUDGET):
        best, bd = None, -1.0
        for r in range(n):
            if r in labelled:
                continue
            m = min(d(r, l) for l in labelled)
            if m > bd:
                best, bd = r, m
        labelled.append(best)
    while len(labelled) < min(BUDGET, n):
        _, scored = rank(header, rows, labelled)
        sc = {r: s for s, r in scored}
        if len(sc) < 2:
            # not enough valid info: keep spreading
            best, bd = None, -1.0
            for r in range(n):
                if r in labelled:
                    continue
                m = min(d(r, l) for l in labelled)
                if m > bd:
                    best, bd = r, m
            labelled.append(best)
            continue
        best, bp = None, None
        for r in range(n):
            if r in labelled:
                continue
            near = sorted((d(r, l), l) for l in sc)[:3]
            ws = [1.0 / (x + 1e-3) for x, _ in near]
            p = sum(w * sc[l] for w, (_, l) in zip(ws, near)) / sum(ws)
            if bp is None or p < bp:
                best, bp = r, p
        labelled.append(best)
    _, scored = rank(header, rows, labelled)
    picks = [r for _, r in scored]
    return labelled, scored, picks


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv>")
        print('RESULT {"labelled": [], "picks": []}')
        return
    header, rows = load(sys.argv[1])
    res = choose(header, rows)
    if len(res) == 2:
        labelled, picks = res
        scored = []
    else:
        labelled, scored, picks = res
    print("Plans to send for review (looked at goals of these rows only; best first):")
    for s, r in scored:
        print(f"row {r}: distance to ideal among reviewed = {s:.4f}")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
