import sys
import json

from ask1 import to_num
from ask2 import build, feature_stats, vectorize, predict


def dist(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def choose(path, budget=12, n_init=5, picks_n=12):
    header, rows, gi, fidx = build(path)
    stats = feature_stats(rows, fidx)
    vecs = [vectorize(r, fidx, stats) for r in rows]
    n = len(rows)
    labelled = []
    known = {}

    def look(i):
        labelled.append(i)
        r = rows[i]
        y = to_num(r[gi]) if gi < len(r) else None
        if y is not None:
            known[i] = y

    if n == 0:
        return [], []
    # initial diverse sample: farthest-point, starting from the row nearest the centre
    start = min(range(n), key=lambda i: sum(v * v for v in vecs[i]))
    look(start)
    while len(labelled) < min(n_init, n, budget):
        best = max((i for i in range(n) if i not in labelled),
                   key=lambda i: min(dist(vecs[i], vecs[j]) for j in labelled))
        look(best)
    # exploit: label the row with the lowest predicted bill
    while len(labelled) < min(budget, n):
        train = [(vecs[i], y) for i, y in known.items()]
        if not train:
            cand = [i for i in range(n) if i not in labelled]
            look(cand[0])
            continue
        best, bp = None, None
        for i in range(n):
            if i in labelled:
                continue
            p = predict(train, vecs[i], k=min(3, len(train)))
            if p == p and (bp is None or p < bp):
                best, bp = i, p
        if best is None:
            break
        look(best)

    train = [(vecs[i], y) for i, y in known.items()]
    scored = []
    for i in range(n):
        if i in known:
            scored.append((known[i], i, True))
        elif i in labelled:
            continue
        elif train:
            p = predict(train, vecs[i], k=min(3, len(train)))
            if p == p:
                scored.append((p, i, False))
    scored.sort(key=lambda t: (t[0], t[1]))
    top = scored[:picks_n]
    return labelled, top


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    labelled, top = choose(sys.argv[1])
    print(f"Looked at the bills of {len(labelled)} rows: {labelled}")
    print("Recommended twelve runs (best first):")
    for v, i, act in top:
        print(f"  row {i}: {'measured' if act else 'predicted'} bill {v:.4f}")
    picks = [i for _, i, _ in top]
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
