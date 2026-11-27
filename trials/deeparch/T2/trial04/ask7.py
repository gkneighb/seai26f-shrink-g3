import sys
import json
import math

from ask1 import load, to_num

GOAL = "Aws-theano-"
BUDGET = 12


def features(header, rows, gi):
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    fi = [i for i in range(len(header)) if i != gi and i not in ignore]
    cols = []
    for i in fi:
        cols.append([to_num(r[i]) if i < len(r) else None for r in rows])
    X = [[0.0] * len(fi) for _ in rows]
    for j, col in enumerate(cols):
        good = [v for v in col if v is not None]
        if not good:
            continue
        m = sum(good) / len(good)
        sd = math.sqrt(sum((v - m) ** 2 for v in good) / len(good)) or 1.0
        for n, v in enumerate(col):
            X[n][j] = ((v if v is not None else m) - m) / sd
    return X


def d2(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def knn(X, known, t, k=3):
    ds = sorted((math.sqrt(d2(X[t], X[m])), m) for m in known)[:k]
    ws = [1.0 / (d + 1e-6) for d, _ in ds]
    return sum(w * known_goal[m] for w, (_, m) in zip(ws, ds)) / sum(ws)


known_goal = {}


def run(path, subset=None):
    header, rows = load(path)
    gi = header.index(GOAL) if GOAL in header else len(header) - 1
    X = features(header, rows, gi)
    cand = [n for n in range(len(rows)) if subset is None or n in subset]
    known_goal.clear()
    labelled = []
    if not cand:
        print("No rows to choose from.")
        print("RESULT " + json.dumps({"labelled": [], "picks": []}))
        return
    if len(cand) <= BUDGET:
        picks = list(cand)
    else:
        dim = len(X[0]) if X[0] else 0
        cen = [sum(X[n][j] for n in cand) / len(cand) for j in range(dim)]
        first = min(cand, key=lambda n: d2(X[n], cen))
        seeds = [first]
        while len(seeds) < 6:
            nxt = max((n for n in cand if n not in seeds),
                      key=lambda n: min(d2(X[n], X[s]) for s in seeds))
            seeds.append(nxt)

        def label(n):
            labelled.append(n)
            g = to_num(rows[n][gi]) if gi < len(rows[n]) else None
            if g is not None:
                known_goal[n] = g

        for s in seeds:
            label(s)
        while len(labelled) < BUDGET:
            rest = [n for n in cand if n not in labelled]
            if not rest or not known_goal:
                break
            best = min(rest, key=lambda n: knn(X, list(known_goal), n))
            label(best)
        score = {}
        for n in cand:
            if n in known_goal:
                score[n] = known_goal[n]
            elif known_goal:
                score[n] = knn(X, list(known_goal), n)
            else:
                score[n] = 0.0
        picks = sorted(cand, key=lambda n: (score[n], n))[:BUDGET]
    print(f"Looked at the bills of {len(labelled)} rows: {labelled}")
    print("Recommended twelve runs (best first):")
    for n in picks:
        tag = f"known bill {known_goal[n]:.4g}" if n in known_goal else \
            (f"estimated bill {knn(X, list(known_goal), n):.4g}" if known_goal else "no estimate")
        print(f"  row {n}: {tag}")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass
    run(sys.argv[1], subset)


if __name__ == "__main__":
    main()
