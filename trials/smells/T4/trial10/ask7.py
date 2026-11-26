import sys
import json

import numpy as np

from ask1 import load, num
from ask4 import heuristic


def pick(path, k=12):
    header, rows = load(path)
    n = len(rows)
    h = heuristic(header, rows)
    order = list(np.argsort(-h))
    # spend the label budget on a spread across the top-ranked methods
    top = order[:min(n, 60)]
    step = max(1, len(top) // k)
    labelled = [int(i) for i in top[::step][:k]]
    gi = [header.index(g) for g in ("Is_LM+", "Is_FE+") if g in header]
    score = {}
    for i in labelled:
        s = 0.0
        for j in gi:
            v = num(rows[i][j]) if j < len(rows[i]) else float("nan")
            if v == v:
                s += v
        score[i] = s
    smelly = sorted([i for i in labelled if score[i] > 0],
                    key=lambda i: (-score[i], -h[i]))
    picks = smelly[:k]
    for i in order:
        if len(picks) >= k:
            break
        i = int(i)
        if i in picks or (i in score and score[i] <= 0):
            continue
        picks.append(i)
    return labelled, picks, score, h


def main():
    labelled, picks, score, h = pick(sys.argv[1])
    print("Recommended methods for deep review (best first):")
    for i in picks:
        tag = f"known smell count {score[i]:g}" if i in score else "predicted by size/complexity/coupling heuristic"
        print(f"- row {i}: {tag} (heuristic {h[i]:.2f})")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
