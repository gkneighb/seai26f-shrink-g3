import sys
import json
import math

from ask1 import load, parse_goal

GOAL = "Aws-theano-"


def to_float(s):
    s = s.strip()
    if s == "" or s == "?":
        return None
    try:
        x = float(s)
    except ValueError:
        return None
    if x != x:
        return None
    return x


def feature_matrix(header, rows):
    cols = [j for j, h in enumerate(header) if h != GOAL and not h.endswith("X")]
    raw = []
    for r in rows:
        raw.append([to_float(r[j]) if j < len(r) else None for j in cols])
    return cols, raw


def build_model(raw, train_idx):
    nf = len(raw[0]) if raw else 0
    means, stds = [], []
    for k in range(nf):
        vs = [raw[i][k] for i in train_idx if raw[i][k] is not None]
        m = sum(vs) / len(vs) if vs else 0.0
        var = sum((v - m) ** 2 for v in vs) / len(vs) if vs else 0.0
        s = math.sqrt(var) or 1.0
        means.append(m)
        stds.append(s)
    return means, stds


def normalize(row, means, stds):
    return [((v if v is not None else means[k]) - means[k]) / stds[k]
            for k, v in enumerate(row)]


def predict(x, train, k=5):
    ds = []
    for z, y in train:
        d = math.sqrt(sum((a - b) ** 2 for a, b in zip(x, z)))
        ds.append((d, y))
    ds.sort(key=lambda t: t[0])
    nn = ds[:k]
    ws = [1.0 / (d + 1e-6) for d, _ in nn]
    return sum(w * y for w, (_, y) in zip(ws, nn)) / sum(ws)


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goals = dict(parse_goal(header, rows))
    if len(sys.argv) > 2:
        targets = []
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").replace("[", " ").replace("]", " ").split():
                try:
                    targets.append(int(p))
                except ValueError:
                    pass
    else:
        targets = [i for i in range(len(rows)) if i not in goals]

    guesses = {}
    if rows:
        _, raw = feature_matrix(header, rows)
        train_idx = list(goals.keys())
        if train_idx:
            means, stds = build_model(raw, train_idx)
            train = [(normalize(raw[i], means, stds), goals[i], i) for i in train_idx]
            ys = sorted(goals.values())
            median = ys[len(ys) // 2]
            for t in targets:
                if t < 0 or t >= len(rows):
                    continue
                x = normalize(raw[t], means, stds)
                tr = [(z, y) for z, y, i in train if i != t]
                g = predict(x, tr) if tr else median
                guesses[str(t)] = {GOAL: round(g, 6)}
        else:
            for t in targets:
                guesses[str(t)] = {GOAL: 0.0}

    print("Predicted training bill for rows to be launched:")
    for k, v in guesses.items():
        print("  row %s: %.4f" % (k, v[GOAL]))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
