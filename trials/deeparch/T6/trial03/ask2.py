import sys, json
from ezr import Tbl, csv


def load(file):
    return Tbl(csv(file))


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def spans(t, rows):
    out = {}
    for c in t.cols.x:
        vs = [r[c.at] for r in rows if isnum(r[c.at])]
        if vs:
            out[c.at] = (min(vs), max(vs))
    return out


def dist(t, sp, a, b):
    d, n = 0.0, 0
    for c in t.cols.x:
        x, y = a[c.at], b[c.at]
        n += 1
        if x == "?" or y == "?":
            d += 0.5 ** 2
        elif isnum(x) and isnum(y) and c.at in sp:
            lo, hi = sp[c.at]
            w = (hi - lo) or 1
            d += ((x - y) / w) ** 2
        else:
            d += 0.0 if x == y else 1.0
    return (d / max(n, 1)) ** 0.5


def predict(t, sp, train, row, y, k=5):
    cands = []
    for r in train:
        v = r[y.at]
        if isnum(v):
            cands.append((dist(t, sp, row, r), v))
    if not cands:
        return 0
    cands.sort(key=lambda p: p[0])
    near = cands[:k]
    ws = [1.0 / (d + 0.01) for d, _ in near]
    return sum(w * v for w, (_, v) in zip(ws, near)) / sum(ws)


def unlabelled(t, r):
    return all(r[y.at] == "?" for y in t.cols.y)


def main(argv):
    t = load(argv[0])
    targets = [i for i, r in enumerate(t.rows) if unlabelled(t, r)]
    extra = {int(a) for a in argv[1:] if a.lstrip("-").isdigit()}
    tset = set(targets) | {i for i in extra if 0 <= i < len(t.rows)}
    train = [r for i, r in enumerate(t.rows)
             if i not in tset and not unlabelled(t, r)]
    sp = spans(t, train or t.rows)
    guesses = {}
    for i in sorted(tset):
        row = t.rows[i]
        g = {}
        for y in t.cols.y:
            g[y.name] = predict(t, sp, train, row, y)
        guesses[str(i)] = g
        desc = ", ".join("%s=%s" % (c.name, row[c.at]) for c in t.cols.x)
        print("row %d: guessed %s | %s" % (
            i, ", ".join("%s=%.4g" % (k, v) for k, v in g.items()), desc))
    if not guesses:
        print("No rows to guess.")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv[1:])
