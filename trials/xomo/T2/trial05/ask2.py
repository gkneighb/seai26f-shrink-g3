import json
import sys

from ask1 import load, goal_cols, to_float


def feature_cols(header):
    gset = set(goal_cols(header))
    cols = []
    for i, h in enumerate(header):
        if i in gset or not h or h == "DATA" or h[-1] == "X":
            continue
        if h[-1] in "+-":
            continue
        cols.append(i)
    return cols


def build_model(header, data, cols, train):
    info = {}
    for c in cols:
        if header[c][0].isupper():
            vs = [to_float(data[i][c]) for i in train
                  if c < len(data[i]) and data[i][c] != "?"]
            vs = [v for v in vs if v is not None]
            if vs:
                info[c] = ("n", min(vs), max(vs))
            else:
                info[c] = ("n", 0.0, 0.0)
        else:
            info[c] = ("s", None, None)
    return info


def dist(info, a, b):
    tot = 0.0
    n = 0
    for c, (kind, lo, hi) in info.items():
        x = a[c] if c < len(a) else "?"
        y = b[c] if c < len(b) else "?"
        if x == "?" or y == "?":
            d = 1.0 if (x == "?" and y == "?") or True else 0.0
        elif kind == "n":
            fx, fy = to_float(x), to_float(y)
            if fx is None or fy is None:
                d = 1.0
            else:
                span = hi - lo
                d = abs(fx - fy) / span if span else 0.0
                d = min(d, 1.0)
        else:
            d = 0.0 if x == y else 1.0
        tot += d * d
        n += 1
    return (tot / n) ** 0.5 if n else 0.0


def predict(header, data, targets, gcols, k=5):
    cols = feature_cols(header)
    train_all = [i for i in range(len(data)) if i not in set(targets)]
    info = build_model(header, data, cols, train_all)
    guesses = {}
    for t in targets:
        ds = []
        for i in train_all:
            ds.append((dist(info, data[t], data[i]), i))
        ds.sort()
        g = {}
        for c in gcols:
            nb = []
            for d, i in ds:
                if c < len(data[i]) and data[i][c] != "?":
                    v = to_float(data[i][c])
                    if v is not None:
                        nb.append((d, v))
                if len(nb) >= k:
                    break
            if nb:
                ws = [1.0 / (d + 1e-6) for d, _ in nb]
                g[header[c]] = sum(w * v for w, (_, v) in zip(ws, nb)) / sum(ws)
            else:
                g[header[c]] = 0.0
        guesses[str(t)] = g
    return guesses


def main():
    path = sys.argv[1]
    header, data = load(path)
    gcols = goal_cols(header)
    targets = []
    for i, r in enumerate(data):
        if gcols and all(c >= len(r) or r[c] == "?" for c in gcols):
            targets.append(i)
    guesses = predict(header, data, targets, gcols)
    print("Guessed goals (nearest-neighbour estimate from costed plans):")
    for t, g in guesses.items():
        print(f"row {t}: " + ", ".join(f"{k}={v:.2f}" for k, v in g.items()))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
