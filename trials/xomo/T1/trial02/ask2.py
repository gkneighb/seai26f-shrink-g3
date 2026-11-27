import csv
import json
import sys


def parse_float(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return [], []
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if r]
    for r in data:
        while len(r) < len(header):
            r.append("?")
    return header, data


def roles(header):
    goals, inputs = [], []
    for i, h in enumerate(header):
        if not h:
            continue
        if h[-1] in "+-":
            goals.append(i)
        elif h[-1] == "X":
            continue
        else:
            inputs.append(i)
    return goals, inputs


def build_model(header, data, inputs):
    kinds = {}
    ranges = {}
    for i in inputs:
        vals = [r[i] for r in data if r[i] != "?"]
        nums = [parse_float(v) for v in vals]
        if header[i][0].isupper() and vals and all(n is not None for n in nums):
            kinds[i] = "num"
            ranges[i] = (min(nums), max(nums))
        else:
            kinds[i] = "sym"
    return kinds, ranges


def dist(a, b, inputs, kinds, ranges):
    d = 0.0
    for i in inputs:
        x, y = a[i], b[i]
        if x == "?" or y == "?":
            d += 1.0
        elif kinds[i] == "num":
            fx, fy = parse_float(x), parse_float(y)
            lo, hi = ranges[i]
            span = hi - lo
            if fx is None or fy is None:
                d += 1.0
            elif span > 0:
                d += ((fx - fy) / span) ** 2
        else:
            d += 0.0 if x == y else 1.0
    return d ** 0.5


def predict(row, idx, data, goals, inputs, kinds, ranges, header, k=5):
    out = {}
    dists = {}
    for j, r in enumerate(data):
        if j == idx:
            continue
        dists[j] = dist(row, r, inputs, kinds, ranges)
    for g in goals:
        cands = []
        for j, d in dists.items():
            v = parse_float(data[j][g])
            if v is not None:
                cands.append((d, v))
        if not cands:
            out[header[g]] = 0.0
            continue
        cands.sort(key=lambda t: t[0])
        near = cands[:k]
        ws = [1.0 / (d + 1e-6) for d, _ in near]
        out[header[g]] = round(sum(w * v for w, (_, v) in zip(ws, near)) / sum(ws), 4)
    return out


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        print('RESULT {"guesses": {}}')
        return
    header, data = load(sys.argv[1])
    goals, inputs = roles(header)
    kinds, ranges = build_model(header, data, inputs)
    if len(sys.argv) > 2:
        targets = []
        for a in sys.argv[2:]:
            try:
                n = int(a)
                if 0 <= n < len(data):
                    targets.append(n)
            except ValueError:
                pass
    else:
        targets = [i for i, r in enumerate(data)
                   if goals and all(r[g] == "?" for g in goals)]
    guesses = {}
    print("Guessed goals (k-nearest-neighbour from costed plans):")
    for t in targets:
        g = predict(data[t], t, data, goals, inputs, kinds, ranges, header)
        guesses[str(t)] = g
        print("row %d: %s" % (t, ", ".join("%s=%s" % (k, v) for k, v in g.items())))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
