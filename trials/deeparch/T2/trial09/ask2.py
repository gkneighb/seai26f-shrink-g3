import sys
import math
import json
import statistics

from ask1 import load, to_num

GOAL = "Aws-theano-"


def build(path, subset=None):
    header, rows = load(path)
    header = [h.strip() for h in header]
    gi = header.index(GOAL)
    feats = [k for k in range(len(header)) if k != gi]
    train, targets = [], []
    for i, r in enumerate(rows):
        g = to_num(r[gi]) if gi < len(r) else None
        if g is None:
            targets.append(i)
        elif subset is None or i in subset:
            train.append((i, g))
    return header, rows, gi, feats, train, targets


def feature_stats(rows, feats, train_idx):
    stats = {}
    for k in feats:
        vals = []
        for i in train_idx:
            if k < len(rows[i]):
                v = to_num(rows[i][k])
                if v is not None:
                    vals.append(v)
        if len(vals) < 2:
            continue
        mu = statistics.mean(vals)
        sd = statistics.pstdev(vals)
        if sd == 0:
            continue
        stats[k] = (mu, sd)
    return stats


def vec(row, stats):
    out = []
    for k, (mu, sd) in stats.items():
        v = to_num(row[k]) if k < len(row) else None
        out.append(0.0 if v is None else (v - mu) / sd)
    return out


def predict(train_vecs, ys, x, k=5):
    ds = []
    for v, y in zip(train_vecs, ys):
        d = math.sqrt(sum((a - b) ** 2 for a, b in zip(v, x)))
        ds.append((d, y))
    ds.sort(key=lambda t: t[0])
    near = ds[:k]
    ws = [1.0 / (d + 1e-6) for d, _ in near]
    return sum(w * y for w, (_, y) in zip(ws, near)) / sum(ws)


def run(path, subset=None):
    header, rows, gi, feats, train, targets = build(path, subset)
    if not targets:
        print("No rows with missing bill to guess.")
        print("RESULT " + json.dumps({"guesses": {}}))
        return
    if not train:
        print("No training data available.")
        print("RESULT " + json.dumps({"guesses": {}}))
        return
    idx = [i for i, _ in train]
    ys = [y for _, y in train]
    stats = feature_stats(rows, feats, idx)
    tv = [vec(rows[i], stats) for i in idx]
    guesses = {}
    print(f"Training on {len(ys)} known runs; guessing {len(targets)} configs.")
    for t in targets:
        g = predict(tv, ys, vec(rows[t], stats))
        guesses[str(t)] = {GOAL: g}
        print(f"Row {t}: expected training bill about {g:.4g}")
    print("RESULT " + json.dumps({"guesses": guesses}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.split(","):
                p = p.strip()
                if p.isdigit():
                    subset.add(int(p))
    run(sys.argv[1], subset)


if __name__ == "__main__":
    main()
