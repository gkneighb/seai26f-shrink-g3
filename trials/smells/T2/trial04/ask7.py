import sys
import json

from ask1 import load, num, pct_ranks
from ask4 import POS, NEG

N = 12


def heuristic(header, rows):
    col = {h: i for i, h in enumerate(header)}

    def get(name):
        i = col.get(name)
        if i is None:
            return [None] * len(rows)
        return [num(r[i]) if i < len(r) else None for r in rows]

    h = [0.0] * len(rows)
    used = 0
    for name in POS:
        if name not in col:
            continue
        used += 1
        for i, p in enumerate(pct_ranks(get(name))):
            h[i] += p
    for name in NEG:
        if name not in col:
            continue
        used += 1
        for i, p in enumerate(pct_ranks(get(name))):
            h[i] += 1 - p
    used = max(used, 1)
    return [x / used for x in h]


def main():
    path = sys.argv[1]
    header, rows = load(path)
    h = heuristic(header, rows)
    order = sorted(range(len(rows)), key=lambda i: (-h[i], i))
    picks = order[:N]
    print("Twelve methods to deep-review, most suspicious first (rows from 0).")
    print("Ranked by a smell heuristic on size, complexity, nesting, coupling and")
    print("data-access metrics; no goal labels were inspected.")
    for i in picks:
        print(f"row {i}: heuristic={h[i]:.3f}")
    print("RESULT " + json.dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main()
