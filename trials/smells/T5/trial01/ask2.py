import sys, json
from ezr import Tbl, csv, some, rounded


def load(path):
    return Tbl(csv(path))


def is_unknown(row, ys):
    return all(row[y.at] == "?" for y in ys)


def predict(tbl, train, row, ys, k=15):
    ds = sorted(((tbl.distx(row, r), j) for j, r in enumerate(train)),
                key=lambda t: t[0])[:k]
    out = {}
    for y in ys:
        num = den = 0.0
        for d, j in ds:
            v = train[j][y.at]
            if v == "?":
                continue
            w = 1.0 / (d + 1e-3)
            num += w * float(v)
            den += w
        out[y.name] = rounded(num / den, 3) if den else 0
    return out


def main(path, extra):
    tbl = load(path)
    ys = tbl.cols.y
    want = set(int(a) for a in extra)
    targets = [i for i, r in enumerate(tbl.rows)
               if is_unknown(r, ys) or i in want]
    tset = set(targets)
    train = [r for i, r in enumerate(tbl.rows)
             if i not in tset and not is_unknown(r, ys)]
    if len(train) > 2000:
        train = some(train, 2000)
    guesses = {}
    for i in targets:
        g = predict(tbl, train, tbl.rows[i], ys)
        guesses[str(i)] = g
        lm, fe = g.get("Is_LM+", 0), g.get("Is_FE+", 0)
        if lm >= .5 and fe >= .5:
            verdict = "both long method and feature envy"
        elif lm >= .5:
            verdict = "long method"
        elif fe >= .5:
            verdict = "feature envy"
        else:
            verdict = "neither smell likely"
        print("row %d: P(LM)=%s P(FE)=%s -> %s" % (i, lm, fe, verdict))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: script.py <csv> [row numbers]")
    main(sys.argv[1], sys.argv[2:])
