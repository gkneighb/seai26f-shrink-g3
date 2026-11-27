import sys, json
from ezr import csv, Tbl, Tree


def is_unknown(row, ys):
    return all(row[y.at] == "?" for y in ys)


def main(path, extra):
    src = list(csv(path))
    tbl = Tbl(src)
    ys = tbl.cols.y
    rows = tbl.rows
    targets = set(extra)
    for i, r in enumerate(rows):
        if is_unknown(r, ys):
            targets.add(i)
    train = [r for i, r in enumerate(rows)
             if i not in targets and all(r[y.at] != "?" for y in ys)]
    trees = {}
    for y in ys:
        if train:
            trees[y.name] = Tree(tbl, train, Y=lambda r, a=y.at: r[a])
    guesses = {}
    for i in sorted(targets):
        if i < 0 or i >= len(rows):
            continue
        g = {}
        for y in ys:
            t = trees.get(y.name)
            g[y.name] = float(t.leaf(tbl, rows[i])) if t else 0.0
        guesses[str(i)] = g
        lm = g.get("Is_LM+", 0)
        fe = g.get("Is_FE+", 0)
        verdict = ("both" if lm >= 0.5 and fe >= 0.5 else
                   "long method" if lm >= 0.5 else
                   "feature envy" if fe >= 0.5 else "neither")
        print("row %d: P(long method)=%.2f P(feature envy)=%.2f -> %s"
              % (i, lm, fe, verdict))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: script.py data.csv [row numbers]")
        sys.exit(1)
    extra = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    main(sys.argv[1], extra)
