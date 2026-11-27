import sys, json
from ezr import csv, Tbl


def dist(a, b, rng):
    d = 0.0
    for j, (x, y) in enumerate(zip(a, b)):
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) \
                and not isinstance(x, bool):
            d += ((x - y) / rng[j]) ** 2 if rng[j] else 0
        else:
            d += 0 if x == y else 1
    return d ** 0.5


def predict(train, row, xs, rng, k=5):
    q = [row[j] for j in xs]
    ds = sorted((dist(q, [r[j] for j in xs], rng_x(rng, xs)), r[-1]) for r in train
                for _ in [0])[:k]
    w = [1 / (d + 1e-3) for d, _ in ds]
    return sum(wi * y for wi, (_, y) in zip(w, ds)) / sum(w)


def rng_x(rng, xs):
    return [rng[j] for j in xs]


def main(file, only=None):
    src = list(csv(file))
    names, data = src[0], src[1:]
    g = len(names) - 1
    for i, n in enumerate(names):
        if n.endswith(("+", "-")):
            g = i
    xs = [i for i, n in enumerate(names)
          if not n.endswith(("+", "-", "X"))]
    lab = [r for r in data if r[g] != "?"]
    train = []
    for r in lab:
        train.append([r[j] for j in xs] + [r[g]])
    rng = []
    for j in range(len(xs)):
        vals = [t[j] for t in train if isinstance(t[j], (int, float))]
        rng.append((max(vals) - min(vals)) if vals else 0)
    mean = sum(r[g] for r in lab) / len(lab) if lab else 0
    out = {}
    for i, r in enumerate(data):
        if r[g] != "?":
            continue
        if only is not None and i not in only:
            continue
        if train:
            q = [r[j] for j in xs]
            ds = sorted((dist(q, t[:-1], rng), t[-1]) for t in train)[:5]
            w = [1 / (d + 1e-3) for d, _ in ds]
            p = sum(wi * y for wi, (_, y) in zip(w, ds)) / sum(w)
        else:
            p = mean
        out[str(i)] = {names[g]: p}
        print("row %d: predicted %s = %.4f" % (i, names[g], p))
    print("RESULT " + json.dumps({"guesses": out}))


if __name__ == "__main__":
    only = {int(a) for a in sys.argv[2:]} if len(sys.argv) > 2 else None
    main(sys.argv[1], only)
