import json
import sys

from ask1 import load, goal_indices, to_float


def feature_indices(header, gi):
    return [i for i, h in enumerate(header)
            if i not in gi and not h.endswith("X") and not h.endswith("+")]


def is_num(name):
    return name[:1].isupper()


def build_stats(header, rows, feats, train):
    stats = {}
    for i in feats:
        if is_num(header[i]):
            vs = [to_float(rows[r][i]) for r in train if i < len(rows[r])]
            vs = [v for v in vs if v is not None]
            if vs:
                stats[i] = (min(vs), max(vs))
            else:
                stats[i] = (0.0, 0.0)
    return stats


def dist(header, a, b, feats, stats):
    tot = 0.0
    n = 0
    for i in feats:
        x = a[i].strip() if i < len(a) else "?"
        y = b[i].strip() if i < len(b) else "?"
        if x == "?" or y == "?" or x == "" or y == "":
            d = 1.0
        elif is_num(header[i]):
            fx, fy = to_float(x), to_float(y)
            if fx is None or fy is None:
                d = 1.0
            else:
                lo, hi = stats[i]
                span = hi - lo
                d = abs(fx - fy) / span if span > 0 else 0.0
        else:
            d = 0.0 if x == y else 1.0
        tot += d * d
        n += 1
    return (tot / n) ** 0.5 if n else 0.0


def predict(header, rows, target, train, feats, gi, stats, k=5):
    ds = sorted((dist(header, rows[target], rows[r], feats, stats), r) for r in train)
    near = ds[:k]
    out = {}
    ws = [1.0 / (d + 1e-3) for d, _ in near]
    tw = sum(ws)
    for g in gi:
        v = sum(w * to_float(rows[r][g]) for w, (_, r) in zip(ws, near)) / tw
        out[header[g]] = round(v, 4)
    return out


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        print('RESULT {"guesses": {}}')
        return
    header, rows = load(sys.argv[1])
    gi = goal_indices(header)
    train, targets = [], []
    for r, row in enumerate(rows):
        vals = [to_float(row[i]) if i < len(row) else None for i in gi]
        if all(v is not None for v in vals):
            train.append(r)
        elif all(v is None for v in vals):
            targets.append(r)
    if len(sys.argv) > 2:
        want = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                if p.isdigit():
                    want.add(int(p))
        targets = [t for t in targets if t in want]
    feats = feature_indices(header, gi)
    stats = build_stats(header, rows, feats, train)
    guesses = {}
    print("Guessed goals (inverse-distance weighted 5 nearest costed plans):")
    for t in targets:
        if train:
            g = predict(header, rows, t, train, feats, gi, stats)
        else:
            g = {header[i]: 0.0 for i in gi}
        guesses[str(t)] = g
        print(f"row {t}: " + ", ".join(f"{k}={v}" for k, v in g.items()))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
