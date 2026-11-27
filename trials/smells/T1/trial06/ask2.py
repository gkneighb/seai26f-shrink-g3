import csv
import json
import sys
import math

GOALS = ["Is_LM+", "Is_FE+"]


def to_num(v):
    v = v.strip()
    if v == "?" or v == "":
        return None
    lv = v.lower()
    if lv == "true":
        return 1.0
    if lv == "false":
        return 0.0
    try:
        return float(v)
    except ValueError:
        return None


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    gidx = [header.index(g) for g in GOALS]
    feats = [i for i, h in enumerate(header)
             if h not in GOALS and not h.endswith("X")]

    def unlabeled(r):
        return all(r[i].strip() == "?" for i in gidx)

    if len(sys.argv) > 2:
        targets = [int(a) for a in sys.argv[2:] if a.isdigit() and int(a) < len(rows)]
    else:
        targets = [i for i, r in enumerate(rows) if unlabeled(r)]
    tset = set(targets)

    train = []
    for i, r in enumerate(rows):
        if i in tset or unlabeled(r):
            continue
        ys = [to_num(r[j]) for j in gidx]
        if any(y is None for y in ys):
            continue
        train.append((r, ys))

    # normalization
    lo, hi = {}, {}
    for i in feats:
        vals = [to_num(r[i]) for r, _ in train]
        vals = [v for v in vals if v is not None]
        lo[i] = min(vals) if vals else 0.0
        hi[i] = max(vals) if vals else 1.0

    def vec(r):
        out = []
        for i in feats:
            v = to_num(r[i])
            if v is None:
                out.append(None)
            else:
                span = hi[i] - lo[i]
                out.append((v - lo[i]) / span if span > 0 else 0.0)
        return out

    tv = [(vec(r), ys) for r, ys in train]

    def dist(a, b):
        s = 0.0
        n = 0
        for x, y in zip(a, b):
            if x is None or y is None:
                continue
            s += (x - y) ** 2
            n += 1
        return math.sqrt(s / n) if n else 1.0

    k = 7
    guesses = {}
    for t in targets:
        q = vec(rows[t])
        ds = sorted(((dist(q, v), ys) for v, ys in tv), key=lambda x: x[0])[:k]
        g = {}
        for gi, name in enumerate(GOALS):
            if not ds:
                g[name] = 0
                continue
            w = sum(1.0 / (d + 1e-6) for d, _ in ds)
            p = sum(ys[gi] / (d + 1e-6) for d, ys in ds) / w
            g[name] = 1 if p >= 0.5 else 0
        guesses[str(t)] = g

    print("Guesses for new methods (1 = has smell): Is_LM+ = long method, Is_FE+ = feature envy")
    for t, g in guesses.items():
        lm, fe = g["Is_LM+"], g["Is_FE+"]
        label = "both" if lm and fe else "long method" if lm else "feature envy" if fe else "neither"
        print(f"row {t}: {label}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
