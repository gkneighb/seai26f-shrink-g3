import sys
import json

from ask1 import load, goal_indexes, score_rows
from ask2 import feature_indexes, build_features, row_vec, dist


def choose(header, data, budget=12, init=5, k=3):
    n = len(data)
    goals = goal_indexes(header)
    feats = feature_indexes(header, set(goals))
    cols = build_features(header, data, feats)
    vecs = [row_vec(r, cols) for r in data]
    budget = min(budget, n)
    if n == 0:
        return [], []
    labelled = [0]
    mind = [dist(vecs[i], vecs[0]) for i in range(n)]
    # diverse seed by farthest-first
    while len(labelled) < min(init, budget):
        best = max((i for i in range(n) if i not in labelled), key=lambda i: mind[i])
        labelled.append(best)
        for i in range(n):
            mind[i] = min(mind[i], dist(vecs[i], vecs[best]))
    # exploit with kNN prediction on labelled scores
    while len(labelled) < budget:
        scored = score_rows(header, data, labelled)
        sc = {m: d for d, m in scored}
        lset = set(labelled)
        bestc, bestv = None, None
        for i in range(n):
            if i in lset:
                continue
            if sc:
                near = sorted((dist(vecs[i], vecs[m]), m) for m in sc)[:k]
                ws = [1.0 / (d + 1e-6) for d, _ in near]
                pred = sum(w * sc[m] for w, (_, m) in zip(ws, near)) / sum(ws)
            else:
                pred = 0.5
            val = pred - 0.3 * mind[i]
            if bestv is None or val < bestv:
                bestc, bestv = i, val
        if bestc is None:
            break
        labelled.append(bestc)
        for i in range(n):
            mind[i] = min(mind[i], dist(vecs[i], vecs[bestc]))
    scored = score_rows(header, data, labelled)
    picks = [m for _, m in scored]
    return labelled, picks, scored


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, data = load(sys.argv[1])
    labelled, picks, scored = choose(header, data)
    print("Twelve plans to send for review (best first). Chosen by sampling diverse plans, "
          "then looking at the goals of the plans most similar to the good ones found so far.")
    for d, m in scored:
        print(f"row {m}: distance from ideal={d:.4f}")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
