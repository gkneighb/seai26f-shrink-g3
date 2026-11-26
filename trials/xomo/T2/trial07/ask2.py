import sys
import json
from ask1 import load, goal_indices


def is_num_col(name):
    return name[:1].isupper()


def feature_indices(header):
    gi = set(goal_indices(header))
    return [i for i, h in enumerate(header) if i not in gi and not h.endswith("X")]


def tofloat(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def build(header, rows):
    gi = goal_indices(header)
    train, targets = [], []
    for n, r in enumerate(rows):
        g = [tofloat(r[i]) if i < len(r) else None for i in gi]
        if all(x is not None for x in g):
            train.append((n, g))
        elif all(x is None for x in g):
            targets.append(n)
    return gi, train, targets


def predict(header, rows, gi, train, targets, k=5):
    fi = feature_indices(header)
    lo, hi = {}, {}
    for i in fi:
        if is_num_col(header[i]):
            v = [tofloat(r[i]) for r in rows if i < len(r)]
            v = [x for x in v if x is not None]
            if v:
                lo[i], hi[i] = min(v), max(v)

    def dist(a, b):
        tot = 0.0
        for i in fi:
            x = a[i] if i < len(a) else "?"
            y = b[i] if i < len(b) else "?"
            if is_num_col(header[i]):
                fx, fy = tofloat(x), tofloat(y)
                if fx is None and fy is None:
                    d = 0.5
                elif fx is None or fy is None:
                    v = fx if fx is not None else fy
                    span = (hi.get(i, 1) - lo.get(i, 0)) or 1.0
                    n = (v - lo.get(i, 0)) / span
                    d = max(n, 1 - n)
                else:
                    span = (hi[i] - lo[i]) or 1.0
                    d = abs(fx - fy) / span
            else:
                if x == "?" or y == "?":
                    d = 1.0
                else:
                    d = 0.0 if x == y else 1.0
            tot += d * d
        return tot ** 0.5

    out = {}
    for t in targets:
        ds = sorted(((dist(rows[t], rows[n]), n, g) for n, g in train),
                    key=lambda z: (z[0], z[1]))[:k]
        if not ds:
            continue
        ws = [1.0 / (d + 1e-6) for d, _, _ in ds]
        sw = sum(ws)
        guess = {}
        for j, i in enumerate(gi):
            guess[header[i]] = round(sum(w * g[j] for w, (_, _, g) in zip(ws, ds)) / sw, 4)
        out[str(t)] = guess
    return out


def main():
    header, rows = load(sys.argv[1])
    gi, train, targets = build(header, rows)
    guesses = predict(header, rows, gi, train, targets)
    print("Guessed goals for unscored plans (weighted average of the 5 most similar costed plans)")
    for n, g in guesses.items():
        print("row %s: %s" % (n, ", ".join("%s=%s" % (k, v) for k, v in g.items())))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
