import sys
import json
import math

from ask1 import load, to_num


def prep(header, rows):
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i, h in enumerate(header)
             if i not in goals and i not in ignore and h[:1].isupper()]
    return goals, feats


def is_missing(r, i):
    return i >= len(r) or r[i].strip() == "?" or to_num(r[i]) is None


def build_matrix(rows, feats, stats=None):
    raw = [[to_num(r[i]) if i < len(r) else None for i in feats] for r in rows]
    if stats is None:
        stats = []
        for j in range(len(feats)):
            vals = [x[j] for x in raw if x[j] is not None]
            if vals:
                m = sum(vals) / len(vals)
                s = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5
            else:
                m, s = 0.0, 0.0
            stats.append((m, s))
    X = []
    for x in raw:
        row = []
        for j, v in enumerate(x):
            m, s = stats[j]
            if v is None or s == 0:
                row.append(0.0)
            else:
                z = (v - m) / s
                row.append(max(-5.0, min(5.0, z)))
        X.append(row)
    return X, stats


def sigmoid(z):
    if z < -30:
        return 0.0
    if z > 30:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


def train_logreg(X, y, epochs=300, lr=0.1, l2=0.01):
    n = len(X)
    d = len(X[0]) if X else 0
    pos = sum(y)
    neg = n - pos
    wp = n / (2.0 * pos) if pos else 1.0
    wn = n / (2.0 * neg) if neg else 1.0
    w = [0.0] * d
    b = 0.0
    for _ in range(epochs):
        gw = [0.0] * d
        gb = 0.0
        for xi, yi in zip(X, y):
            p = sigmoid(sum(a * c for a, c in zip(w, xi)) + b)
            e = (p - yi) * (wp if yi else wn)
            for j in range(d):
                gw[j] += e * xi[j]
            gb += e
        for j in range(d):
            w[j] -= lr * (gw[j] / n + l2 * w[j])
        b -= lr * gb / n
    return w, b


def predict(w, b, x):
    return sigmoid(sum(a * c for a, c in zip(w, x)) + b)


def main():
    if len(sys.argv) < 2:
        print("usage: script <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    goals, feats = prep(header, rows)
    targets = [k for k, r in enumerate(rows)
               if goals and all(is_missing(r, g) for g in goals)]
    labeled = [k for k, r in enumerate(rows)
               if goals and all(not is_missing(r, g) for g in goals)]
    guesses = {}
    if targets:
        Xl, stats = build_matrix([rows[k] for k in labeled], feats)
        Xt, _ = build_matrix([rows[k] for k in targets], feats, stats)
        for g in goals:
            y = [1 if to_num(rows[k][g]) > 0 else 0 for k in labeled]
            if not y:
                preds = [0] * len(targets)
            elif sum(y) == 0 or sum(y) == len(y):
                preds = [y[0]] * len(targets)
            else:
                w, b = train_logreg(Xl, y)
                preds = [1 if predict(w, b, x) >= 0.5 else 0 for x in Xt]
            for k, p in zip(targets, preds):
                guesses.setdefault(str(k), {})[header[g]] = p
    print("Guesses for new methods (1 = has the smell):")
    for k in targets:
        d = guesses[str(k)]
        lm = d.get("Is_LM+")
        fe = d.get("Is_FE+")
        if lm and fe:
            verdict = "both long method and feature envy"
        elif lm:
            verdict = "long method"
        elif fe:
            verdict = "feature envy"
        else:
            verdict = "neither"
        print("row %d: %s" % (k, verdict))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
