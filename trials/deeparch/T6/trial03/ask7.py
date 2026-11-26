import sys, json
from ezr import Tbl, csv, srand, the


def load(file):
    return Tbl(csv(file))


def choose(t, idxs, budget=12):
    # Work on a table of just the allowed rows, so row identity maps back to the csv row number.
    sub = t.clone([t.rows[i] for i in idxs])
    pos = {id(t.rows[i]): i for i in idxs}
    lab = sub.acquirer(min(budget, len(idxs)))
    lab = lab[:budget]
    # Top up unused budget with rows closest in x to the best row seen so far.
    if lab and len(lab) < min(budget, len(idxs)):
        have = {id(r) for r in lab}
        best = lab[0]
        rest = sorted((r for r in sub.rows if id(r) not in have),
                      key=lambda r: sub.distx(best, r))
        for r in rest[:min(budget, len(idxs)) - len(lab)]:
            lab.append(r)
    lab = sorted(lab, key=sub.Y())
    return [pos[id(r)] for r in lab]


def main(argv):
    t = load(argv[0])
    idxs = list(range(len(t.rows)))
    if len(argv) > 1:
        want = {int(a) for a in argv[1:] if a.lstrip("-").isdigit()}
        idxs = [i for i in idxs if i in want]
    srand(the.seed)
    order = choose(t, idxs)
    y = t.cols.y[0]
    print("Labelled %d configs (budget 12); the cheapest of them first:" % len(order))
    for i in order:
        r = t.rows[i]
        desc = ", ".join("%s=%s" % (c.name, r[c.at]) for c in t.cols.x)
        print("row %d: bill=%s | %s" % (i, r[y.at], desc))
    print("Recommended twelve runs: " + ", ".join(str(i) for i in order))
    print("RESULT " + json.dumps({"labelled": order, "picks": order}))


if __name__ == "__main__":
    main(sys.argv[1:])
