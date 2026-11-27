import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if r]
    return header, data


def to_num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def roles(header):
    feats, goals = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h[-1] in "+-":
            goals.append(i)
        else:
            feats.append(i)
    return feats, goals


def is_missing(v):
    return v == "?" or v == ""


def build_model(header, data):
    feats, goals = roles(header)
    numeric = {i: header[i][0].isupper() for i in feats}
    rng = {}
    for i in feats:
        if numeric[i]:
            vals = [to_num(r[i]) for r in data if i < len(r)]
            vals = [v for v in vals if v is not None]
            if vals:
                rng[i] = (min(vals), max(vals))
            else:
                rng[i] = (0.0, 0.0)
    return feats, goals, numeric, rng


def dist(a, b, feats, numeric, rng):
    total, n = 0.0, 0
    for i in feats:
        x, y = a[i], b[i]
        if is_missing(x) or is_missing(y):
            continue
        if numeric[i]:
            fx, fy = to_num(x), to_num(y)
            if fx is None or fy is None:
                d = 0.0 if x == y else 1.0
            else:
                lo, hi = rng[i]
                d = abs(fx - fy) / (hi - lo) if hi > lo else 0.0
        else:
            d = 0.0 if x == y else 1.0
        total += d * d
        n += 1
    if n == 0:
        return 1e9
    return (total / n) ** 0.5


def predict(row, train, goals, feats, numeric, rng, header, k=5):
    out = {}
    for g in goals:
        cands = []
        for t in train:
            v = to_num(t[g]) if g < len(t) else None
            if v is None:
                continue
            cands.append((dist(row, t, feats, numeric, rng), v))
        if not cands:
            out[header[g]] = 0.0
            continue
        cands.sort(key=lambda c: c[0])
        near = cands[:k]
        wsum = sum(1.0 / (d + 1e-3) for d, _ in near)
        val = sum(v / (d + 1e-3) for d, v in near) / wsum
        out[header[g]] = round(val, 4)
    return out


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, data = load(sys.argv[1])
    feats, goals, numeric, rng = build_model(header, data)
    pad = [r + ["?"] * (len(header) - len(r)) for r in data]
    data = pad

    if len(sys.argv) > 2:
        targets = []
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    targets.append(int(p))
                except ValueError:
                    pass
        targets = [t for t in targets if 0 <= t < len(data)]
    else:
        targets = [i for i, r in enumerate(data)
                   if goals and all(is_missing(r[g]) for g in goals)]

    tset = set(targets)
    train = [r for i, r in enumerate(data)
             if i not in tset and any(not is_missing(r[g]) for g in goals)]

    guesses = {}
    for i in targets:
        guesses[str(i)] = predict(data[i], train, goals, feats, numeric, rng, header)

    print("Estimated goals for uncosted plans (nearest-neighbour from %d costed projects):" % len(train))
    for i in targets:
        g = guesses[str(i)]
        print("Row %d: " % i + ", ".join("%s=%s" % (k, v) for k, v in g.items()))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
