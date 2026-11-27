import sys, json
from ezr import Tbl, csv, shuffle, keysort, srand


def isq(v):
    return v == "?"


def num(v):
    return float(v) if not isinstance(v, str) else 0.0


def guess_rows(tbl, targets, k=7, cap=1500):
    ys = tbl.cols.y
    tset = set(targets)
    train = [r for i, r in enumerate(tbl.rows)
             if i not in tset and all(not isq(r[y.at]) for y in ys)]
    if len(train) > cap:
        train = shuffle(train)[:cap]
    out = {}
    for i in targets:
        row = tbl.rows[i]
        if not train:
            out[i] = {y.name: 0.0 for y in ys}
            continue
        near = keysort(train, lambda r: tbl.distx(row, r))[:k]
        out[i] = {y.name: sum(num(r[y.at]) for r in near) / len(near)
                  for y in ys}
    return out


def main(argv):
    srand(1)
    tbl = Tbl(csv(argv[1]))
    ys = tbl.cols.y
    if len(argv) > 2:
        targets = [int(a) for a in argv[2:]]
    else:
        targets = [i for i, r in enumerate(tbl.rows)
                   if all(isq(r[y.at]) for y in ys)]
    res = guess_rows(tbl, targets)
    for i in targets:
        g = res[i]
        label = []
        for name, p in g.items():
            label.append("%s=%.2f" % (name, p))
        lm = g.get("Is_LM+", 0) >= 0.5
        fe = g.get("Is_FE+", 0) >= 0.5
        verdict = ("both" if lm and fe else "long method" if lm
                   else "feature envy" if fe else "neither")
        print("row %d: %s -> likely %s" % (i, ", ".join(label), verdict))
    print("RESULT " + json.dumps(
        {"guesses": {str(i): res[i] for i in targets}}))


if __name__ == "__main__":
    main(sys.argv)
