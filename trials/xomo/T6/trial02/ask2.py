import sys, json
from ezr import Tbl, csv, Num


def load(path):
    return Tbl(csv(path))


def dist(t, a, b):
    tot, n = 0.0, 0
    for c in t.cols.x:
        x, y = a[c.at], b[c.at]
        if isinstance(c, Num) and not isinstance(x, str) and not isinstance(y, str):
            d = c.dist(x, y)
        else:
            d = 1 if (x != y or x == "?") else 0
        tot += d * d
        n += 1
    return (tot / (n or 1)) ** 0.5


def is_blank(t, r):
    return all(r[y.at] == "?" for y in t.cols.y)


def has_all(t, r):
    return all(r[y.at] != "?" for y in t.cols.y)


def guess(t, targets, k=5):
    known = [r for i, r in enumerate(t.rows)
             if i not in targets and has_all(t, r)]
    out = {}
    for i in targets:
        r = t.rows[i]
        if not known:
            out[str(i)] = {y.name: y.mid() for y in t.cols.y}
            continue
        near = sorted(((dist(t, r, k2), j) for j, k2 in enumerate(known)))[:k]
        ws = [1.0 / (d + 1e-3) for d, _ in near]
        g = {}
        for y in t.cols.y:
            v = sum(w * known[j][y.at] for w, (_, j) in zip(ws, near)) / sum(ws)
            g[y.name] = round(v, 4)
        out[str(i)] = g
    return out


def main(argv):
    t = load(argv[1])
    if len(argv) > 2:
        targets = [int(a) for a in argv[2:] if 0 <= int(a) < len(t.rows)]
    else:
        targets = [i for i, r in enumerate(t.rows) if is_blank(t, r)]
    guesses = guess(t, set(targets) if targets else set()) if targets else {}
    if targets:
        guesses = guess(t, targets)
    print("Guessed goals (nearest-neighbour average of costed plans):")
    for i, g in guesses.items():
        print("row %s  %s" % (i, ", ".join("%s=%s" % kv for kv in g.items())))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv)
