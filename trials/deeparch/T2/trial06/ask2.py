import sys
import json
from ask1 import load

GOAL = "Aws-theano-"


def to_float(s):
    s = s.strip()
    if s == "" or s == "?":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def predict_all(header, rows, targets, k=5):
    goal = header.index(GOAL)
    feats = [i for i, h in enumerate(header)
             if i != goal and not h.endswith("X")]
    table = []
    for row in rows:
        table.append([to_float(row[i]) if i < len(row) else None for i in feats])
    # column stats from all rows
    means, scales = [], []
    for j in range(len(feats)):
        col = [r[j] for r in table if r[j] is not None]
        if col:
            m = sum(col) / len(col)
            sd = (sum((x - m) ** 2 for x in col) / len(col)) ** 0.5
        else:
            m, sd = 0.0, 1.0
        means.append(m)
        scales.append(sd if sd > 0 else 1.0)
    norm = [[((r[j] if r[j] is not None else means[j]) - means[j]) / scales[j]
             for j in range(len(feats))] for r in table]

    train = []
    for n, row in enumerate(rows):
        if len(row) > goal:
            v = to_float(row[goal])
            if v is not None:
                train.append((n, v))
    if not train:
        return {}
    overall = sum(v for _, v in train) / len(train)
    out = {}
    for t in targets:
        dists = []
        for n, v in train:
            if n == t:
                continue
            d = sum((a - b) ** 2 for a, b in zip(norm[t], norm[n])) ** 0.5
            dists.append((d, v))
        dists.sort()
        near = dists[:k]
        if not near:
            out[t] = overall
            continue
        w = [1.0 / (d + 1e-6) for d, _ in near]
        out[t] = sum(wi * v for wi, (_, v) in zip(w, near)) / sum(w)
    return out


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goal = header.index(GOAL)
    if len(sys.argv) > 2:
        targets = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
        targets = [t for t in targets if 0 <= t < len(rows)]
    else:
        targets = [n for n, r in enumerate(rows)
                   if len(r) > goal and r[goal].strip() == "?"]
    preds = predict_all(header, rows, targets)
    print("Guessed training bill (nearest-neighbour estimate from past runs):")
    guesses = {}
    for t in targets:
        if t in preds:
            guesses[str(t)] = {GOAL: round(preds[t], 6)}
            print(f"row {t}: estimated bill = {preds[t]:.4f}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
