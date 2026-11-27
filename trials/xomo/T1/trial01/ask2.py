import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if r]
    return header, data


def roles(header):
    info = []
    for i, h in enumerate(header):
        if h.endswith("X"):
            kind = "skip"
        elif h[-1] in "+-":
            kind = "goal"
        elif h[0].isupper():
            kind = "num"
        else:
            kind = "sym"
        info.append(kind)
    return info


def tonum(s):
    try:
        return float(s)
    except ValueError:
        return None


def predict(header, data, targets, k=5):
    kinds = roles(header)
    feats = [i for i, t in enumerate(kinds) if t in ("num", "sym")]
    goals = [i for i, t in enumerate(kinds) if t == "goal"]
    lo, hi = {}, {}
    for i in feats:
        if kinds[i] == "num":
            vals = [tonum(r[i]) for r in data if i < len(r) and r[i] != "?" and tonum(r[i]) is not None]
            if vals:
                lo[i], hi[i] = min(vals), max(vals)

    def dist(a, b):
        s, n = 0.0, 0
        for i in feats:
            if i >= len(a) or i >= len(b):
                continue
            x, y = a[i], b[i]
            if x == "?" or y == "?":
                continue
            if kinds[i] == "num":
                fx, fy = tonum(x), tonum(y)
                if fx is None or fy is None or i not in lo:
                    continue
                span = (hi[i] - lo[i]) or 1.0
                d = (fx - fy) / span
            else:
                d = 0.0 if x == y else 1.0
            s += d * d
            n += 1
        if n == 0:
            return float("inf")
        return (s / n) ** 0.5

    out = {}
    for t in targets:
        row = data[t]
        scored = []
        for j, r in enumerate(data):
            if j == t:
                continue
            scored.append((dist(row, r), j))
        scored.sort()
        guess = {}
        for g in goals:
            nb = []
            for d, j in scored:
                v = tonum(data[j][g]) if g < len(data[j]) else None
                if v is None:
                    continue
                nb.append((d, v))
                if len(nb) >= k:
                    break
            if not nb:
                guess[header[g]] = 0.0
                continue
            ws = [1.0 / (d + 1e-6) for d, _ in nb]
            guess[header[g]] = sum(w * v for w, (_, v) in zip(ws, nb)) / sum(ws)
        out[str(t)] = guess
    return out


def main():
    header, data = load(sys.argv[1])
    kinds = roles(header)
    goals = [i for i, t in enumerate(kinds) if t == "goal"]
    if len(sys.argv) > 2:
        targets = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
        targets = [t for t in targets if 0 <= t < len(data)]
    else:
        targets = [j for j, r in enumerate(data)
                   if all(g >= len(r) or r[g] == "?" for g in goals)]
    guesses = predict(header, data, targets)
    print("Estimated goals for %d uncosted plan(s) (nearest-neighbour from costed projects):" % len(targets))
    for t in targets:
        g = guesses[t if isinstance(t, str) else str(t)]
        print("row %d: " % t + ", ".join("%s=%.2f" % (k, v) for k, v in g.items()))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
