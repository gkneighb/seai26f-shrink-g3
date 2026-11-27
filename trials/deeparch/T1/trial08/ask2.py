import sys
import csv
import json
import math


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def tofloat(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def main():
    path = sys.argv[1]
    header, data = load(path)
    header = [h.strip() for h in header]
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i in range(len(header)) if i not in goals and i not in ignore]

    # feature typing: numeric if all non-missing values parse
    numeric = {}
    for i in feats:
        vals = [r[i].strip() for r in data if i < len(r) and r[i].strip() != "?"]
        numeric[i] = all(tofloat(v) is not None for v in vals)

    stats = {}
    for i in feats:
        if numeric[i]:
            vs = [tofloat(r[i]) for r in data if i < len(r) and tofloat(r[i]) is not None]
            if vs:
                m = sum(vs) / len(vs)
                sd = math.sqrt(sum((v - m) ** 2 for v in vs) / len(vs)) or 1.0
            else:
                m, sd = 0.0, 1.0
            stats[i] = (m, sd)

    def dist(a, b):
        d = 0.0
        for i in feats:
            x, y = a[i].strip(), b[i].strip()
            if numeric[i]:
                m, sd = stats[i]
                fx = tofloat(x)
                fy = tofloat(y)
                fx = m if fx is None else fx
                fy = m if fy is None else fy
                d += ((fx - fy) / sd) ** 2
            else:
                d += 0.0 if x == y else 1.0
        return math.sqrt(d)

    def is_missing(r, g):
        return g >= len(r) or r[g].strip() == "?"

    extra = set()
    for a in sys.argv[2:]:
        try:
            extra.add(int(a))
        except ValueError:
            pass

    targets = []
    for n, r in enumerate(data):
        if any(is_missing(r, g) for g in goals) or n in extra:
            targets.append(n)

    guesses = {}
    k = 5
    for n in targets:
        r = data[n]
        entry = {}
        for g in goals:
            train = [(m, tofloat(rr[g])) for m, rr in enumerate(data)
                     if m != n and not is_missing(rr, g) and tofloat(rr[g]) is not None]
            if not train:
                entry[header[g]] = 0.0
                continue
            ds = sorted((dist(r, data[m]), v) for m, v in train)[:k]
            ws = [1.0 / (d + 1e-6) for d, _ in ds]
            pred = sum(w * v for w, (_, v) in zip(ws, ds)) / sum(ws)
            entry[header[g]] = pred
        guesses[str(n)] = entry
        print("Row %d: estimated %s" % (n, ", ".join("%s = %.4f" % (k_, v) for k_, v in entry.items())))

    if not guesses:
        print("No rows to guess.")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
