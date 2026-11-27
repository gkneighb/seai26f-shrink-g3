import sys
import csv
import json


def parse_header(header):
    cols = []
    for i, name in enumerate(header):
        name = name.strip()
        if name.endswith("X"):
            role = "ignore"
        elif name.endswith("+") or name.endswith("-"):
            role = "goal"
        else:
            role = "num" if name[:1].isupper() else "sym"
        cols.append((i, name, role))
    return cols


def to_num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    data = [[c.strip() for c in r] for r in rows[1:] if r]
    return header, data


def predict(target, train, feats, ranges, goal_idx, k=5):
    dists = []
    for r in train:
        if r[goal_idx] == "?" or to_num(r[goal_idx]) is None:
            continue
        d = 0.0
        for i, role in feats:
            a, b = target[i], r[i]
            if a == "?" or b == "?":
                d += 1.0
            elif role == "num":
                x, y = to_num(a), to_num(b)
                if x is None or y is None:
                    d += 1.0
                else:
                    lo, hi = ranges[i]
                    span = (hi - lo) or 1.0
                    d += ((x - y) / span) ** 2
            else:
                d += 0.0 if a == b else 1.0
        dists.append((d ** 0.5, float(r[goal_idx])))
    if not dists:
        return 0.0
    dists.sort(key=lambda t: t[0])
    near = dists[:k]
    wsum = sum(1.0 / (d + 1e-6) for d, _ in near)
    return sum(v / (d + 1e-6) for d, v in near) / wsum


def main():
    path = sys.argv[1]
    header, data = load(path)
    cols = parse_header(header)
    goals = [(i, n) for i, n, r in cols if r == "goal"]
    feats = [(i, r) for i, n, r in cols if r in ("num", "sym")]
    goal_idx = [i for i, _ in goals]

    def all_missing(r):
        return all(r[i] == "?" for i in goal_idx)

    if len(sys.argv) > 2:
        targets = [int(x) for x in sys.argv[2:] if x.lstrip("-").isdigit()]
    else:
        targets = [n for n, r in enumerate(data) if all_missing(r)]
    tset = set(targets)
    train = [r for n, r in enumerate(data) if n not in tset and not all_missing(r)]

    ranges = {}
    for i, role in feats:
        if role == "num":
            vals = [to_num(r[i]) for r in data if to_num(r[i]) is not None]
            ranges[i] = (min(vals), max(vals)) if vals else (0, 1)

    guesses = {}
    for n in targets:
        if n < 0 or n >= len(data):
            continue
        g = {}
        for gi, name in goals:
            g[name] = round(predict(data[n], train, feats, ranges, gi), 4)
        guesses[str(n)] = g

    print("Estimated goals for unscored plans (k-nearest-neighbour from costed projects):")
    for n, g in guesses.items():
        print("row", n, ", ".join("%s=%s" % (k, v) for k, v in g.items()))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
