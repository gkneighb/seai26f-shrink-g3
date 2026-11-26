import csv
import json
import math
import sys


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def to_num(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def predict_all(header, rows, targets):
    goal_idx = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feat_idx = [i for i, h in enumerate(header)
                if i not in goal_idx and not h.endswith("X")]
    gi = goal_idx[0] if goal_idx else len(header) - 1

    # feature kinds
    numeric = {}
    for i in feat_idx:
        vals = [r[i] for r in rows if i < len(r) and r[i].strip() != "?"]
        numeric[i] = all(to_num(v) is not None for v in vals)

    stats = {}
    for i in feat_idx:
        if numeric[i]:
            vs = [to_num(r[i]) for r in rows if i < len(r) and to_num(r[i]) is not None]
            m = sum(vs) / len(vs) if vs else 0.0
            sd = math.sqrt(sum((v - m) ** 2 for v in vs) / len(vs)) if vs else 1.0
            stats[i] = (m, sd or 1.0)

    def vec(r):
        out = []
        for i in feat_idx:
            v = r[i].strip() if i < len(r) else "?"
            if numeric[i]:
                x = to_num(v)
                m, sd = stats[i]
                out.append(0.0 if x is None else (x - m) / sd)
            else:
                out.append(v)
        return out

    train = []
    for n, r in enumerate(rows):
        if n in targets:
            continue
        y = to_num(r[gi]) if gi < len(r) else None
        if y is not None:
            train.append((vec(r), y))
    overall = sum(y for _, y in train) / len(train) if train else 0.0

    def dist(a, b):
        s = 0.0
        for x, y in zip(a, b):
            if isinstance(x, str) or isinstance(y, str):
                s += 0.0 if x == y else 1.0
            else:
                s += (x - y) ** 2
        return math.sqrt(s)

    preds = {}
    k = 5
    for n in targets:
        if not train:
            preds[n] = overall
            continue
        v = vec(rows[n])
        ds = sorted(((dist(v, t), y) for t, y in train), key=lambda p: p[0])[:k]
        w = [1.0 / (d + 1e-6) for d, _ in ds]
        preds[n] = sum(wi * y for wi, (_, y) in zip(w, ds)) / sum(w)
    return header[gi], preds


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    goal_idx = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    gi = goal_idx[0] if goal_idx else len(header) - 1

    if len(sys.argv) > 2:
        targets = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
        targets = [t for t in targets if 0 <= t < len(rows)]
    else:
        targets = [n for n, r in enumerate(rows)
                   if gi < len(r) and r[gi].strip() == "?"]

    name, preds = predict_all(header, rows, set(targets))
    guesses = {}
    for n in targets:
        guesses[str(n)] = {name: round(preds[n], 4)}
        print(f"Row {n}: estimated bill ({name}) = {preds[n]:.4f}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
