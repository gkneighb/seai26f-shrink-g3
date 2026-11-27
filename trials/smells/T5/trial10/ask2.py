import sys, json
from ezr import Tbl, Tree, csv, Num


def load(path):
    rows = list(csv(path))
    return rows[0], rows[1:]


def guess(header, data, targets):
    tbl = Tbl([header] + data)
    ys = tbl.cols.y
    known = [r for r in data if all(r[y.at] != "?" for y in ys)]
    out = {}
    trees = {}
    for y in ys:
        if known:
            at = y.at
            trees[y.name] = Tree(tbl, known, lambda r, at=at: r[at], Num)
    for i in targets:
        row = data[i]
        g = {}
        for y in ys:
            if y.name in trees:
                v = trees[y.name].leaf(tbl, row)
                g[y.name] = max(0.0, min(1.0, float(v)))
            else:
                g[y.name] = 0.0
        out[str(i)] = g
    return out


def main():
    path = sys.argv[1]
    header, data = load(path)
    ycols = [j for j, n in enumerate(header) if n.endswith(("+", "-"))]
    unknown = [i for i, r in enumerate(data)
               if all(r[j] == "?" for j in ycols)]
    extra = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    targets = sorted(set(unknown) | {e for e in extra if 0 <= e < len(data)})
    guesses = guess(header, data, targets)
    for k, g in guesses.items():
        print("row %s: " % k + ", ".join(
            "%s=%.2f" % (n, v) for n, v in g.items()))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
