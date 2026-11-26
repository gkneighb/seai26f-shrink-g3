import json
import sys

from ask1 import load, score_rows
from ask2 import feature_cols, build_model, dist


def select(path, budget=10, init=5, k=3, npick=12):
    header, data = load(path)
    n = len(data)
    cols = feature_cols(header)
    info = build_model(header, data, cols, list(range(n)))
    cache = {}

    def d(a, b):
        key = (a, b) if a < b else (b, a)
        if key not in cache:
            cache[key] = dist(info, data[a], data[b])
        return cache[key]

    labelled = []
    if n == 0:
        return header, data, [], []
    # farthest-point initial sample (uses features only)
    labelled.append(0)
    while len(labelled) < min(init, n):
        best = max((i for i in range(n) if i not in labelled),
                   key=lambda i: min(d(i, j) for j in labelled))
        labelled.append(best)

    def predictions():
        scored, _ = score_rows(header, data, labelled)
        sc = {i: s for s, i in scored}
        pred = {}
        if not sc:
            return sc, pred
        for i in range(n):
            if i in labelled:
                continue
            nb = sorted((d(i, j), j) for j in sc)[:k]
            ws = [1.0 / (x + 1e-6) for x, _ in nb]
            pred[i] = sum(w * sc[j] for w, (_, j) in zip(ws, nb)) / sum(ws)
        return sc, pred

    while len(labelled) < min(budget, n):
        sc, pred = predictions()
        if not pred:
            rest = [i for i in range(n) if i not in labelled]
            labelled.append(rest[0])
            continue
        nxt = min(pred, key=lambda i: pred[i])
        labelled.append(nxt)

    sc, pred = predictions()
    ranking = [(s, i) for i, s in sc.items()] + [(p, i) for i, p in pred.items()]
    ranking.sort()
    picks = [i for _, i in ranking[:npick]]
    return header, data, labelled, picks, sc, pred


def main():
    header, data, labelled, picks, sc, pred = select(sys.argv[1])
    print(f"Looked at the goals of {len(labelled)} plans: {labelled}")
    print("Recommended twelve plans for full review (best first):")
    for i in picks:
        if i in sc:
            print(f"row {i}: score={sc[i]:.4f} (measured)")
        else:
            print(f"row {i}: predicted score={pred[i]:.4f} (estimated from similar plans)")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
