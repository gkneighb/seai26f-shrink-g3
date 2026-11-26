import sys, json
from ezr import Tbl, Tree, Num, csv


def load(path):
    return Tbl(csv(path))


def is_missing(row, goals):
    return all(row[g.at] == "?" for g in goals)


def is_labeled(row, goals):
    return all(row[g.at] != "?" for g in goals)


def guess(tbl):
    goals = tbl.cols.y
    labeled = [r for r in tbl.rows if is_labeled(r, goals)]
    guesses = {}
    models = {}
    for g in goals:
        if len(labeled) >= 2:
            at = g.at
            models[g.name] = Tree(tbl, labeled, (lambda r, at=at: r[at]), Num)
        else:
            models[g.name] = None
    for i, r in enumerate(tbl.rows):
        if is_missing(r, goals):
            out = {}
            for g in goals:
                m = models[g.name]
                v = m.leaf(tbl, r) if m is not None else 0.0
                out[g.name] = round(float(v), 4)
            guesses[str(i)] = out
    return guesses


def main(argv):
    tbl = load(argv[1])
    guesses = guess(tbl)
    print("Guessed probabilities (long method = Is_LM+, feature envy = Is_FE+):")
    for k, v in guesses.items():
        print("row %s: %s" % (k, ", ".join("%s=%s" % (a, b) for a, b in v.items())))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv)
