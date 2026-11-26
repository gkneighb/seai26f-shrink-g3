import json
import sys
import math

from ask1 import load, to_num


def goal_cols(header):
    return [i for i, h in enumerate(header) if h and h[-1] in "+-"]


def feature_cols(header, goals):
    return [i for i, h in enumerate(header)
            if i not in goals and not h.endswith("X")]


def build(header, rows, targets, goals, feats):
    train = []
    for i, r in enumerate(rows):
        if i in targets:
            continue
        ys = [to_num(r[g]) if g < len(r) else None for g in goals]
        if any(y is None for y in ys):
            continue
        train.append((i, ys))
    return train


def predict(header, rows, targets):
    goals = goal_cols(header)
    feats = feature_cols(header, goals)

    def fv(r):
        return [to_num(r[c]) if c < len(r) else None for c in feats]

    allf = {i: fv(r) for i, r in enumerate(rows)}
    train = build(header, rows, targets, goals, feats)
    means, stds = [], []
    for j in range(len(feats)):
        col = [allf[i][j] for i, _ in train if allf[i][j] is not None]
        if not col:
            means.append(0.0)
            stds.append(1.0)
            continue
        m = sum(col) / len(col)
        s = math.sqrt(sum((x - m) ** 2 for x in col) / len(col))
        means.append(m)
        stds.append(s if s > 0 else 1.0)

    def norm(v):
        return [((x if x is not None else means[j]) - means[j]) / stds[j]
                for j, x in enumerate(v)]

    tnorm = [(norm(allf[i]), ys) for i, ys in train]
    out = {}
    k = 5
    for t in sorted(targets):
        x = norm(allf[t])
        guess = {}
        if not tnorm:
            continue
        d = []
        for v, ys in tnorm:
            dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(x, v)))
            d.append((dist, ys))
        d.sort(key=lambda p: p[0])
        nb = d[:k]
        ws = [1.0 / (dd + 1e-6) for dd, _ in nb]
        sw = sum(ws)
        for gi, g in enumerate(goals):
            guess[header[g]] = sum(w * ys[gi] for w, (_, ys) in zip(ws, nb)) / sw
        out[t] = guess
    return out


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goals = goal_cols(header)
    if len(sys.argv) > 2:
        targets = set(int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit())
        targets = {t for t in targets if 0 <= t < len(rows)}
    else:
        targets = set()
        for i, r in enumerate(rows):
            if all(g >= len(r) or to_num(r[g]) is None for g in goals):
                targets.add(i)
    guesses = predict(header, rows, targets)
    print("Guessed training bills (nearest-neighbour on similar configs):")
    for t in sorted(guesses):
        for name, v in guesses[t].items():
            print(f"  row {t}: {name} ~ {v:.4g}")
    print("RESULT " + json.dumps(
        {"guesses": {str(t): g for t, g in sorted(guesses.items())}}))


if __name__ == "__main__":
    main()
