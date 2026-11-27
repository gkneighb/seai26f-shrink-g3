import sys
import json

from ask1 import load, goal_indices, to_num


def feature_indices(header):
    gi = set(goal_indices(header))
    out = []
    for i, h in enumerate(header):
        if i in gi or not h or h.endswith("X") or h == "DATA":
            continue
        out.append(i)
    return out


def build_ranges(header, data, feats):
    ranges = {}
    for i in feats:
        if header[i][0].isupper():
            vals = [to_num(r[i]) for r in data if i < len(r)]
            vals = [v for v in vals if v is not None]
            if vals:
                ranges[i] = (min(vals), max(vals))
    return ranges


def distance(header, a, b, feats, ranges):
    total = 0.0
    n = 0
    for i in feats:
        x = a[i] if i < len(a) else "?"
        y = b[i] if i < len(b) else "?"
        if header[i][0].isupper():
            xv, yv = to_num(x), to_num(y)
            if xv is None or yv is None or i not in ranges:
                d = 1.0
            else:
                lo, hi = ranges[i]
                d = abs(xv - yv) / (hi - lo) if hi > lo else 0.0
        else:
            d = 1.0 if (x == "?" or y == "?" or x != y) else 0.0
        total += d * d
        n += 1
    return (total / n) ** 0.5 if n else 0.0


def predict(header, data, k=5):
    gi = goal_indices(header)
    feats = feature_indices(header)
    ranges = build_ranges(header, data, feats)
    train, targets = [], []
    for r, row in enumerate(data):
        vals = [to_num(row[i]) if i < len(row) else None for i in gi]
        if all(v is not None for v in vals):
            train.append((r, vals))
        elif all(v is None for v in vals):
            targets.append(r)
    guesses = {}
    for t in targets:
        if not train:
            break
        ds = sorted(
            (distance(header, data[t], data[r], feats, ranges), r, v) for r, v in train
        )[:k]
        ws = [1.0 / (d + 1e-6) for d, _, _ in ds]
        sw = sum(ws)
        g = {}
        for j, i in enumerate(gi):
            g[header[i]] = round(sum(w * v[j] for w, (_, _, v) in zip(ws, ds)) / sw, 4)
        guesses[str(t)] = g
    return guesses


def main():
    header, data = load(sys.argv[1])
    guesses = predict(header, data)
    if not guesses:
        print("No rows with unknown goals found.")
    for r, g in guesses.items():
        print(f"row {r} guessed: " + ", ".join(f"{k}={v}" for k, v in g.items()))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
