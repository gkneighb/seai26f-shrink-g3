import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r and any(c.strip() for c in r)]
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:]]
    return header, data


def roles(header):
    goals, feats = [], []
    for i, h in enumerate(header):
        if h.endswith("+") or h.endswith("-"):
            goals.append(i)
        elif h.endswith("X"):
            continue
        else:
            feats.append(i)
    return goals, feats


def num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def build_model(header, data, goals, feats):
    numeric = {}
    for i in feats:
        if header[i][0].isupper():
            vals = [num(r[i]) for r in data if i < len(r) and r[i] != "?"]
            vals = [v for v in vals if v is not None]
            if vals:
                numeric[i] = (min(vals), max(vals))
    return numeric


def dist(a, b, feats, header, numeric):
    total, n = 0.0, 0
    for i in feats:
        if i >= len(a) or i >= len(b):
            continue
        x, y = a[i], b[i]
        if x == "?" or y == "?" or x == "" or y == "":
            continue
        if i in numeric:
            fx, fy = num(x), num(y)
            if fx is None or fy is None:
                continue
            lo, hi = numeric[i]
            rng = (hi - lo) or 1.0
            d = (fx - fy) / rng
        elif header[i][0].isupper():
            continue
        else:
            d = 0.0 if x == y else 1.0
        total += d * d
        n += 1
    if n == 0:
        return 1e9
    return (total / n) ** 0.5


def predict(row, train, header, goals, feats, numeric, k=5):
    scored = sorted(((dist(row, t, feats, header, numeric), t) for t in train),
                    key=lambda p: p[0])
    out = {}
    for g in goals:
        pairs = []
        for d, t in scored:
            v = num(t[g]) if g < len(t) else None
            if v is not None:
                pairs.append((d, v))
            if len(pairs) >= k:
                break
        if not pairs:
            out[header[g]] = 0.0
            continue
        ws = [1.0 / (d + 1e-3) for d, _ in pairs]
        out[header[g]] = round(sum(w * v for w, (_, v) in zip(ws, pairs)) / sum(ws), 4)
    return out


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, data = load(sys.argv[1])
    goals, feats = roles(header)
    numeric = build_model(header, data, goals, feats)

    def unknown(r):
        return all(g >= len(r) or r[g] == "?" or r[g] == "" for g in goals)

    if len(sys.argv) > 2:
        targets = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
        targets = [t for t in targets if 0 <= t < len(data)]
    else:
        targets = [i for i, r in enumerate(data) if unknown(r)]

    tset = set(targets)
    train = [r for i, r in enumerate(data)
             if i not in tset and not unknown(r)]

    guesses = {}
    for i in targets:
        guesses[str(i)] = predict(data[i], train, header, goals, feats, numeric)

    print("Estimates for uncosted plans (nearest-neighbour on %d costed projects):" % len(train))
    for i, g in guesses.items():
        print("Row %s: %s" % (i, ", ".join("%s=%s" % (k, v) for k, v in g.items())))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
