import sys, json
from ezr import Tbl, csv


def load(path):
    return Tbl(csv(path))


def is_missing(row, ys):
    return all(row[y.at] == "?" for y in ys)


def guess(tbl, targets, labelled, k=11):
    out = {}
    ys = tbl.cols.y
    for ri in targets:
        row = tbl.rows[ri]
        ds = sorted(((tbl.distx(row, r), j) for j, r in enumerate(labelled)),
                    key=lambda p: p[0])[:k]
        g = {}
        for y in ys:
            num = den = 0.0
            for d, j in ds:
                v = labelled[j][y.at]
                if v == "?":
                    continue
                w = 1.0 / (d + 1e-3)
                num += w * float(v)
                den += w
            g[y.name] = round(num / den, 4) if den else 0.0
        out[ri] = g
    return out


def main(argv):
    tbl = load(argv[1])
    ys = tbl.cols.y
    wanted = set()
    for a in argv[2:]:
        try:
            wanted.add(int(a))
        except ValueError:
            pass
    targets = [i for i, r in enumerate(tbl.rows)
               if is_missing(r, ys) or i in wanted]
    labelled = [r for r in tbl.rows
                if not any(r[y.at] == "?" for y in ys)]
    guesses = guess(tbl, targets, labelled) if labelled else {
        i: {y.name: 0.0 for y in ys} for i in targets}
    for i in targets:
        g = guesses[i]
        lm = g.get("Is_LM+", 0) >= 0.5
        fe = g.get("Is_FE+", 0) >= 0.5
        verdict = ("both long method and feature envy" if lm and fe else
                   "long method" if lm else
                   "feature envy" if fe else "neither smell")
        print("row %d: Is_LM+=%.2f Is_FE+=%.2f -> %s" %
              (i, g.get("Is_LM+", 0), g.get("Is_FE+", 0), verdict))
    print("RESULT " + json.dumps({"guesses": {str(i): g for i, g in guesses.items()}}))


if __name__ == "__main__":
    main(sys.argv)
