import sys, json
from ezr import csv


def roles(names):
    xs, ys = [], []
    for at, s in enumerate(names):
        if s.endswith("X"):
            continue
        if s.endswith(("+", "-")):
            ys.append(at)
        else:
            xs.append(at)
    return xs, ys


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def build(path):
    rows = list(csv(path))
    return rows[0], rows[1:]


def make_dist(names, xs, rows):
    lo, hi = {}, {}
    for at in xs:
        vals = [r[at] for r in rows if isnum(r[at])]
        if vals:
            lo[at], hi[at] = min(vals), max(vals)

    def gap(at, a, b):
        if a == "?" and b == "?":
            return 1.0
        if at in lo and names[at][:1].isupper():
            span = (hi[at] - lo[at]) or 1
            if a == "?" or not isnum(a):
                na = None
            else:
                na = (a - lo[at]) / span
            if b == "?" or not isnum(b):
                nb = None
            else:
                nb = (b - lo[at]) / span
            if na is None and nb is None:
                return 1.0
            if na is None:
                na = 0 if nb > 0.5 else 1
            if nb is None:
                nb = 0 if na > 0.5 else 1
            return abs(na - nb)
        return 0.0 if a == b else 1.0

    def dist(r1, r2):
        s = 0.0
        for at in xs:
            s += gap(at, r1[at], r2[at]) ** 2
        return (s / (len(xs) or 1)) ** 0.5

    return dist


def predict(names, rows, targets, k=5):
    xs, ys = roles(names)
    unl = lambda r: all(r[a] == "?" for a in ys)
    known = [r for r in rows if all(isnum(r[a]) for a in ys)]
    dist = make_dist(names, xs, rows)
    out = {}
    for i in targets:
        r = rows[i]
        near = sorted(known, key=lambda z: dist(r, z))[:k]
        guess = {}
        for a in ys:
            if not near:
                guess[names[a]] = 0
                continue
            ws = [1.0 / (dist(r, z) + 1e-3) for z in near]
            m = sum(w * z[a] for w, z in zip(ws, near)) / sum(ws)
            guess[names[a]] = round(m, 4)
        out[str(i)] = guess
    return out


def main(path, picks=None):
    names, rows = build(path)
    xs, ys = roles(names)
    targets = [i for i, r in enumerate(rows)
               if all(r[a] == "?" for a in ys)]
    for p in picks or []:
        try:
            p = int(p)
        except ValueError:
            continue
        if 0 <= p < len(rows) and p not in targets:
            targets.append(p)
    guesses = predict(names, rows, targets)
    print("Guessed goals (k-nearest labelled plans, distance weighted):")
    for i, g in guesses.items():
        print("row %s: %s" % (i, ", ".join("%s=%s" % kv for kv in g.items())))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
