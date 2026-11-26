import sys
import json
from ask1 import load, goal_indices
from ask2 import feature_indices, is_num_col, tofloat

BUDGET = 12
SEEDS = 6


def make_dist(header, rows):
    fi = feature_indices(header)
    lo, hi = {}, {}
    for i in fi:
        if is_num_col(header[i]):
            v = [tofloat(r[i]) for r in rows if i < len(r)]
            v = [x for x in v if x is not None]
            if v:
                lo[i], hi[i] = min(v), max(v)

    def dist(a, b):
        tot = 0.0
        for i in fi:
            x = rows[a][i] if i < len(rows[a]) else "?"
            y = rows[b][i] if i < len(rows[b]) else "?"
            if is_num_col(header[i]):
                fx, fy = tofloat(x), tofloat(y)
                if fx is None or fy is None:
                    d = 0.5
                else:
                    d = abs(fx - fy) / ((hi[i] - lo[i]) or 1.0)
            else:
                d = 0.5 if (x == "?" or y == "?") else (0.0 if x == y else 1.0)
            tot += d * d
        return tot ** 0.5

    return dist


def goals(header, rows, n, gi):
    g = []
    for i in gi:
        x = tofloat(rows[n][i]) if i < len(rows[n]) else None
        if x is None:
            return None
        g.append(x)
    return g


def scores_of(header, labelled, gi):
    valid = {n: g for n, g in labelled.items() if g is not None}
    if not valid:
        return {}
    lo = [min(g[k] for g in valid.values()) for k in range(len(gi))]
    hi = [max(g[k] for g in valid.values()) for k in range(len(gi))]
    out = {}
    for n, g in valid.items():
        t = 0.0
        for k, i in enumerate(gi):
            d = (g[k] - lo[k]) / ((hi[k] - lo[k]) or 1.0)
            if header[i].endswith("+"):
                d = 1 - d
            t += d * d
        out[n] = (t / len(gi)) ** 0.5
    return out


def predict(dist, sc, n, k=3):
    ds = sorted((dist(n, m), m) for m in sc)[:k]
    ws = [1.0 / (d + 1e-6) for d, _ in ds]
    return sum(w * sc[m] for w, (_, m) in zip(ws, ds)) / sum(ws)


def choose(header, rows):
    gi = goal_indices(header)
    N = len(rows)
    dist = make_dist(header, rows)
    labelled = {}
    order = []

    def label(n):
        labelled[n] = goals(header, rows, n, gi)
        order.append(n)

    if N == 0:
        return [], []
    label(0)
    while len(order) < min(SEEDS, N):
        best = max((n for n in range(N) if n not in labelled),
                   key=lambda n: (min(dist(n, m) for m in order), -n))
        label(best)
    while len(order) < min(BUDGET, N):
        sc = scores_of(header, labelled, gi)
        un = [n for n in range(N) if n not in labelled]
        if not sc:
            label(un[0])
            continue
        n = min(un, key=lambda n: (predict(dist, sc, n), n))
        label(n)
    sc = scores_of(header, labelled, gi)
    est = {}
    for n in range(N):
        if n in sc:
            est[n] = sc[n]
        elif n in labelled:
            continue
        elif sc:
            est[n] = predict(dist, sc, n)
    picks = sorted(est, key=lambda n: (est[n], n))[:BUDGET]
    return order, picks


def main():
    header, rows = load(sys.argv[1])
    order, picks = choose(header, rows)
    print("Recommended twelve plans for full review (best first): " + ", ".join(map(str, picks)))
    print("Goals were looked at for only %d rows: %s" % (len(order), ", ".join(map(str, order))))
    print("Other rows were ranked by similarity to those costed plans.")
    print("RESULT " + json.dumps({"labelled": order, "picks": picks}))


if __name__ == "__main__":
    main()
