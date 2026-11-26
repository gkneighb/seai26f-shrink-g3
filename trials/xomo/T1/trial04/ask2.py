import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if r]
    return header, data


def num(v):
    if v == "?" or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def roles(header):
    goals, feats = [], []
    for i, h in enumerate(header):
        if h[-1] == "X":
            continue
        if h[-1] in "+-":
            if h[0].isupper():
                goals.append(i)
        elif h[0].isupper():
            feats.append(i)
    return feats, goals


def predict(header, data, targets, k=5):
    feats, goals = roles(header)
    table = [[num(r[i]) if i < len(r) else None for i in range(len(header))] for r in data]
    # keep only features that parse as numbers somewhere
    feats = [i for i in feats if any(t[i] is not None for t in table)]
    lo, hi = {}, {}
    for i in feats:
        vals = [t[i] for t in table if t[i] is not None]
        lo[i], hi[i] = min(vals), max(vals)

    def dist(a, b):
        s, n = 0.0, 0
        for i in feats:
            if a[i] is None or b[i] is None:
                continue
            span = hi[i] - lo[i] or 1.0
            s += ((a[i] - b[i]) / span) ** 2
            n += 1
        return (s / n) ** 0.5 if n else float("inf")

    out = {}
    for t in targets:
        row = table[t]
        guess = {}
        for g in goals:
            cands = []
            for j, other in enumerate(table):
                if j == t or other[g] is None:
                    continue
                cands.append((dist(row, other), other[g]))
            cands.sort(key=lambda x: x[0])
            top = cands[:k]
            if top:
                guess[header[g]] = sum(v for _, v in top) / len(top)
            else:
                guess[header[g]] = 0.0
        out[str(t)] = guess
    return out


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, data = load(sys.argv[1])
    feats, goals = roles(header)
    if len(sys.argv) > 2:
        targets = [int(x) for x in sys.argv[2:]]
    else:
        targets = [i for i, r in enumerate(data)
                   if all(num(r[g]) is None for g in goals)]
    guesses = predict(header, data, targets)
    for r, g in guesses.items():
        print("Row %s estimated: " % r + ", ".join("%s=%.2f" % (k, v) for k, v in g.items()))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
