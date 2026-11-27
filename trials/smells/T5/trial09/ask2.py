import sys, json
import ezr


def load(path):
    rows = list(ezr.csv(path))
    return rows[0], rows[1:]


def guess(header, rows, targets):
    tbl = ezr.Tbl([header] + rows)
    ys = tbl.cols.y
    labeled = [r for r in tbl.rows if all(r[y.at] != "?" for y in ys)]
    out = {}
    trees = {}
    for y in ys:
        at = y.at
        if len(labeled) >= 2:
            trees[at] = ezr.Tree(tbl, labeled, Y=lambda r, at=at: float(r[at]),
                                 acc=ezr.Num)
    for n in targets:
        row = tbl.rows[n]
        g = {}
        for y in ys:
            if y.at in trees:
                p = trees[y.at].leaf(tbl, row)
            else:
                p = 0
            g[y.name] = round(float(p), 4)
        out[str(n)] = g
    return out


def main(argv):
    header, rows = load(argv[1])
    ysat = [i for i, h in enumerate(header) if h.endswith(("+", "-"))]
    targets = [n for n, r in enumerate(rows)
               if all(r[a] == "?" for a in ysat)]
    for a in argv[2:]:
        try:
            n = int(a)
        except ValueError:
            continue
        if 0 <= n < len(rows) and n not in targets:
            targets.append(n)
    targets.sort()
    guesses = guess(header, rows, targets)
    for n in targets:
        g = guesses[str(n)]
        lm = g.get("Is_LM+", 0)
        fe = g.get("Is_FE+", 0)
        if lm >= .5 and fe >= .5:
            v = "both long method and feature envy"
        elif lm >= .5:
            v = "long method"
        elif fe >= .5:
            v = "feature envy"
        else:
            v = "neither"
        print("row %d: P(long method)=%.2f P(feature envy)=%.2f -> %s"
              % (n, lm, fe, v))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv)
