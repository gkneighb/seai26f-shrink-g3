import sys, json
from ezr import Tbl, Tree, csv


def labelled(t, row):
    return all(isinstance(row[c.at], (int, float)) and not isinstance(row[c.at], bool)
               for c in t.cols.y)


def main(file, picks=None):
    t = Tbl(csv(file))
    ys = t.cols.y
    train = [r for r in t.rows if labelled(t, r)]
    if picks:
        targets = [i for i in picks if 0 <= i < len(t.rows)]
    else:
        targets = [i for i, r in enumerate(t.rows)
                   if all(r[c.at] == "?" for c in ys)]
    trees = {}
    for c in ys:
        if train:
            at = c.at
            trees[c.name] = Tree(t, train, lambda r, at=at: r[at])
    guesses = {}
    for i in targets:
        row = t.rows[i]
        g = {}
        for c in ys:
            tr = trees.get(c.name)
            g[c.name] = round(float(tr.leaf(t, row)), 4) if tr else 0.0
        guesses[str(i)] = g
    print("Guesses (probability-like score per smell; near 1 = likely smelly):")
    for k, g in guesses.items():
        lm = g.get("Is_LM+", 0)
        fe = g.get("Is_FE+", 0)
        if lm >= 0.5 and fe >= 0.5:
            verdict = "both"
        elif lm >= 0.5:
            verdict = "long method"
        elif fe >= 0.5:
            verdict = "feature envy"
        else:
            verdict = "neither likely"
        print("row %s: %s -> %s" % (k, g, verdict))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    args = sys.argv[1:]
    picks = [int(a) for a in args[1:]] if len(args) > 1 else None
    main(args[0], picks)
