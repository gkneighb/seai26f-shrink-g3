import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if r]
    return header, data


def roles(header):
    xs, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h[-1] in "+-":
            goals.append(i)
        else:
            xs.append(i)
    return xs, goals


def tonum(v):
    try:
        return float(v)
    except ValueError:
        return None


def predict(header, data, targets, xs, goals, k=5):
    train = [i for i, r in enumerate(data)
             if i not in targets and all(r[g] != "?" and tonum(r[g]) is not None for g in goals)]
    isnum = {c: header[c][0].isupper() for c in xs}
    lo, hi = {}, {}
    for c in xs:
        if isnum[c]:
            vals = [tonum(data[i][c]) for i in range(len(data)) if data[i][c] != "?" and tonum(data[i][c]) is not None]
            if vals:
                lo[c], hi[c] = min(vals), max(vals)
            else:
                lo[c] = hi[c] = 0

    def dist(a, b):
        s = 0.0
        for c in xs:
            x, y = a[c], b[c]
            if x == "?" or y == "?":
                s += 1
                continue
            if isnum[c]:
                fx, fy = tonum(x), tonum(y)
                if fx is None or fy is None:
                    s += 1
                    continue
                rng = hi[c] - lo[c]
                s += ((fx - fy) / rng) ** 2 if rng else 0
            else:
                s += 0 if x == y else 1
        return s ** 0.5

    out = {}
    for t in targets:
        ds = sorted((dist(data[t], data[i]), i) for i in train)[:k]
        res = {}
        for g in goals:
            if not ds:
                res[header[g]] = 0.0
                continue
            ws = [1.0 / (d + 1e-6) for d, _ in ds]
            tot = sum(ws)
            res[header[g]] = round(sum(w * tonum(data[i][g]) for w, (d, i) in zip(ws, ds)) / tot, 4)
        out[str(t)] = res
    return out


def main():
    header, data = load(sys.argv[1])
    xs, goals = roles(header)
    if len(sys.argv) > 2:
        targets = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    else:
        targets = [i for i, r in enumerate(data) if all(r[g] == "?" for g in goals)]
    targets = [t for t in targets if 0 <= t < len(data)]
    guesses = predict(header, data, set(targets), xs, goals)
    print("Guesses for unestimated plans (nearest-neighbour estimates from costed plans):")
    for t, res in guesses.items():
        print("row", t, res)
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
