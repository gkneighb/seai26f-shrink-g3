import sys, json
from ezr import csv


def load(file):
    rows = list(csv(file))
    return rows[0], rows[1:]


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def setup(header, data):
    goals = [i for i, h in enumerate(header) if h[-1:] in "+-"]
    xs = [i for i, h in enumerate(header)
          if h[-1:] not in "+-" and h[-1:] != "X" and h[-1:] != "!"]
    info = {}
    for i in xs:
        vals = [r[i] for r in data if i < len(r) and r[i] != "?"]
        if vals and all(isnum(v) for v in vals):
            info[i] = ("n", min(vals), max(vals))
        elif header[i][:1].islower():
            info[i] = ("s", 0, 0)
        # uppercase-named columns holding text are skipped
    return goals, info


def dist(info, a, b):
    d, n = 0.0, 0
    for i, (k, lo, hi) in info.items():
        x, y = a[i], b[i]
        n += 1
        if x == "?" and y == "?":
            d += 1
        elif k == "n":
            rng = (hi - lo) or 1
            if x == "?":
                y = (y - lo) / rng; x = 0 if y > .5 else 1
            elif y == "?":
                x = (x - lo) / rng; y = 0 if x > .5 else 1
            else:
                x, y = (x - lo) / rng, (y - lo) / rng
            d += (x - y) ** 2
        else:
            d += 0 if (x == y and x != "?") else 1
    return (d / max(n, 1)) ** 0.5


def predict(row, train, goals, info, k=5):
    near = sorted(train, key=lambda t: dist(info, row, t))[:k]
    ws = [1.0 / (dist(info, row, t) + 1e-3) for t in near]
    out = {}
    for g in goals:
        out[g] = sum(w * t[g] for w, t in zip(ws, near)) / sum(ws)
    return out


def main(argv):
    header, data = load(argv[1])
    goals, info = setup(header, data)
    asked = []
    for a in argv[2:]:
        for s in a.split(","):
            if s.strip().lstrip("-").isdigit():
                asked.append(int(s))
    if asked:
        targets = [i for i in asked if 0 <= i < len(data)]
    else:
        targets = [i for i, r in enumerate(data)
                   if all(r[g] == "?" for g in goals)]
    tset = set(targets)
    train = [r for i, r in enumerate(data) if i not in tset
             and all(isnum(r[g]) for g in goals)]
    guesses = {}
    for i in targets:
        if not train:
            break
        p = predict(data[i], train, goals, info)
        guesses[str(i)] = {header[g]: round(v, 4) for g, v in p.items()}
        print("row", i, guesses[str(i)])
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv)
