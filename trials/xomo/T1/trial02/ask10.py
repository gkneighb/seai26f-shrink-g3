import csv
import json
import math
import random
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r and any(c.strip() for c in r)]
    xs, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("-") or h.endswith("+"):
            goals.append(i)
        elif h[0].isupper():
            xs.append(i)
    return header, rows, xs, goals


def num(s):
    try:
        s = s.strip()
        if s == "?" or s == "":
            return None
        return float(s)
    except Exception:
        return None


def prep(rows, xs, goals, header):
    X, G = [], []
    for r in rows:
        r = r + [""] * (len(header) - len(r))
        X.append([num(r[i]) for i in xs])
        G.append([num(r[i]) for i in goals])
    return X, G


def make_scorer(G, goals, header, idxs):
    # normalise using only the given rows; handle maximise goals
    los, his = [], []
    for k in range(len(goals)):
        vals = [G[i][k] for i in idxs if G[i][k] is not None]
        los.append(min(vals) if vals else 0.0)
        his.append(max(vals) if vals else 1.0)

    def score(i):
        tot = 0.0
        for k, gi in enumerate(goals):
            v = G[i][k]
            rng = his[k] - los[k]
            n = 0.0 if rng == 0 else (v - los[k]) / rng
            if header[gi].endswith("+"):
                n = 1 - n
            tot += n * n
        return math.sqrt(tot / len(goals))
    return score


def best_of(G, goals, header, idxs):
    sc = make_scorer(G, goals, header, idxs)
    return min(idxs, key=lambda i: (sc(i), i))


def dist(a, b, spans):
    d = 0.0
    for k in range(len(a)):
        if a[k] is None or b[k] is None or spans[k] == 0:
            continue
        d += ((a[k] - b[k]) / spans[k]) ** 2
    return d


def picker(X, G, goals, header, valid, seed=1, budget=12):
    rng = random.Random(seed)
    nx = len(X[0]) if X else 0
    spans = []
    for k in range(nx):
        v = [X[i][k] for i in valid if X[i][k] is not None]
        spans.append(max(v) - min(v) if v else 0)
    seen = rng.sample(valid, min(budget // 2, len(valid)))
    while len(seen) < min(budget, len(valid)):
        b = best_of(G, goals, header, seen)
        rest = [i for i in valid if i not in seen]
        nxt = min(rest, key=lambda i: (dist(X[i], X[b], spans), i))
        seen.append(nxt)
    return best_of(G, goals, header, seen), seen


def main(path, extra):
    header, rows, xs, goals = load(path)
    X, G = prep(rows, xs, goals, header)
    valid = [i for i in range(len(rows)) if all(v is not None for v in G[i])]
    if not valid:
        print("no usable rows")
        print('RESULT {"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": 0}')
        return
    full = make_scorer(G, goals, header, valid)
    pick, seen = picker(X, G, goals, header, valid)
    rrng = random.Random(12345)
    rsample = rrng.sample(valid, min(12, len(valid)))
    rpick = best_of(G, goals, header, rsample)
    best = min(valid, key=lambda i: (full(i), i))

    cand = {"picker": pick, "random": rpick, "best": best}
    scores = {k: full(v) for k, v in cand.items()}
    distinct = []
    for s in sorted(scores.values()):
        if not distinct or s - distinct[-1] > 1e-9:
            distinct.append(s)
    ranks = {k: next(j for j, d in enumerate(distinct) if abs(scores[k] - d) <= 1e-9)
             for k in scores}

    names = [header[g] for g in goals]
    print("Goals (all minimised unless +): " + ", ".join(names))
    print("Score = distance from ideal after min-max scaling over all rows (0 is best).")
    for k in ("picker", "random", "best"):
        i = cand[k]
        vals = ", ".join(f"{n}={G[i][j]:g}" for j, n in enumerate(names))
        print(f"{k:7s} row {i:5d} score {scores[k]:.4f} rank {ranks[k]}  {vals}")
    print(f"Picker looked at {len(seen)} rows; random sample of {len(rsample)} rows.")
    for a in extra:
        try:
            i = int(a)
            print(f"row {i}: " + ", ".join(f"{n}={G[i][j]}" for j, n in enumerate(names)))
        except Exception:
            pass
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2:])
