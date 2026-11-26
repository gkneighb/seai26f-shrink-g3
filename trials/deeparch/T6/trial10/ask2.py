import sys, json
from ezr import Tbl, csv


def predict(train, target, xs, gi, k=5):
    # normalise each x column by its range, then take a distance-weighted mean of k nearest bills
    spans = []
    for c in xs:
        vals = [r[c] for r in train if isinstance(r[c], (int, float))]
        spans.append((min(vals), (max(vals) - min(vals)) or 1) if vals else (0, 1))
    def dist(r):
        d = 0.0
        for c, (lo, sp) in zip(xs, spans):
            a, b = r[c], target[c]
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                d += ((a - b) / sp) ** 2
            else:
                d += 0 if a == b else 1
        return d ** 0.5
    near = sorted(((dist(r), r[gi]) for r in train), key=lambda p: p[0])[:k]
    w = [1.0 / (d + 1e-3) for d, _ in near]
    return sum(wi * y for wi, (_, y) in zip(w, near)) / sum(w)


def main(path, picks=None):
    t = Tbl(csv(path))
    gi = t.cols.y[0].at
    name = t.cols.names[gi]
    xs = [c.at for c in t.cols.x]
    rows = t.rows
    if picks:
        targets = [int(p) for p in picks]
    else:
        targets = [i for i, r in enumerate(rows) if r[gi] == "?"]
    tset = set(targets)
    train = [r for i, r in enumerate(rows)
             if i not in tset and isinstance(r[gi], (int, float))]
    guesses = {}
    if train:
        mean = sum(r[gi] for r in train) / len(train)
    for i in targets:
        g = predict(train, rows[i], xs, gi) if train else 0.0
        guesses[str(i)] = {name: g}
        print("row", i, "guessed", name, round(g, 4))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
