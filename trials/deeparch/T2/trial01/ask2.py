import sys
import json
import math

from ask1 import load

GOAL = "Aws-theano-"


def num(s):
    s = s.strip()
    if s == "" or s == "?":
        return None
    try:
        x = float(s)
    except ValueError:
        return None
    if x != x:
        return None
    return x


def build(header, rows):
    gi = header.index(GOAL)
    feats = [j for j, h in enumerate(header) if j != gi and not h.endswith("X")]
    cols = {}
    for j in feats:
        vs = [num(r[j]) for r in rows if len(r) > j]
        vs = [v for v in vs if v is not None]
        if vs:
            m = sum(vs) / len(vs)
            sd = math.sqrt(sum((v - m) ** 2 for v in vs) / len(vs)) or 1.0
        else:
            m, sd = 0.0, 1.0
        cols[j] = (m, sd)
    return gi, feats, cols


def vec(row, feats, cols):
    out = []
    for j in feats:
        v = num(row[j]) if len(row) > j else None
        m, sd = cols[j]
        out.append(0.0 if v is None else (v - m) / sd)
    return out


def predict(x, train, k=5):
    ds = []
    for t, y in train:
        d = math.sqrt(sum((a - b) ** 2 for a, b in zip(x, t)))
        ds.append((d, y))
    ds.sort(key=lambda p: p[0])
    nb = ds[:k]
    w = [1.0 / (d + 1e-6) for d, _ in nb]
    return sum(wi * y for wi, (_, y) in zip(w, nb)) / sum(w)


def main():
    path = sys.argv[1]
    header, rows = load(path)
    gi, feats, cols = build(header, rows)
    if len(sys.argv) > 2:
        targets = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    else:
        targets = [i for i, r in enumerate(rows)
                   if len(r) > gi and r[gi].strip() == "?"]
    tset = set(targets)
    train = []
    for i, r in enumerate(rows):
        if i in tset or len(r) <= gi:
            continue
        y = num(r[gi])
        if y is None:
            continue
        train.append((vec(r, feats, cols), y))
    guesses = {}
    if train:
        ys = sorted(y for _, y in train)
        med = ys[len(ys) // 2]
    else:
        med = 0.0
    for i in targets:
        if i < 0 or i >= len(rows):
            continue
        x = vec(rows[i], feats, cols)
        g = predict(x, train) if train else med
        guesses[str(i)] = {GOAL: g}
        print("row %d: guessed training bill %.4g" % (i, g))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
