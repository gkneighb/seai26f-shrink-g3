import sys, json
from ezr import Tbl, Tree, csv, the, srand


def load(path):
    return Tbl(csv(path))


def is_missing(v):
    return v == "?"


def guess_rows(tbl, targets):
    ys = tbl.cols.y
    train = [r for r in tbl.rows if all(not is_missing(r[y.at]) for y in ys)]
    out = {}
    for y in ys:
        at = y.at
        if train:
            t = Tree(tbl, train, Y=lambda r, at=at: float(r[at]))
        else:
            t = None
        for n in targets:
            p = t.leaf(tbl, tbl.rows[n]) if t else 0.0
            out.setdefault(n, {})[y.name] = round(float(p), 4)
    return out


def main(argv):
    srand(the.seed)
    tbl = load(argv[1])
    ys = tbl.cols.y
    targets = [n for n, r in enumerate(tbl.rows)
               if all(is_missing(r[y.at]) for y in ys)]
    for a in argv[2:]:
        try:
            n = int(a)
        except ValueError:
            continue
        if 0 <= n < len(tbl.rows) and n not in targets:
            targets.append(n)
    guesses = guess_rows(tbl, targets)
    for n in targets:
        g = guesses[n]
        lm = g.get("Is_LM+", 0)
        fe = g.get("Is_FE+", 0)
        both = lm * fe
        print("row %d: P(long method)=%.2f P(feature envy)=%.2f guess=%s" % (
            n, lm, fe,
            "both" if lm >= .5 and fe >= .5 else
            "long method" if lm >= .5 else
            "feature envy" if fe >= .5 else "neither"))
    print("RESULT " + json.dumps({"guesses": {str(n): guesses[n] for n in targets}}))


if __name__ == "__main__":
    main(sys.argv)
