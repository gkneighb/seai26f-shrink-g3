import sys, json
from ezr import Tbl, csv


def load(path):
    return Tbl(csv(path))


def score(t, names, row):
    # primary: distance to heaven over both smell goals (0 = both smells)
    d = t.disty(row)
    # tie-break: size/complexity/coupling indicators
    extra = 0.0
    for n in ("LOC_method", "CYCLO_method", "ATFD_method",
              "MAXNESTING_method", "FANOUT_method", "CINT_method"):
        if n in names:
            c = t.cols.all[names.index(n)]
            v = row[c.at]
            if v != "?":
                extra += c.norm(v)
    return (round(d, 9), -extra)


def main(argv):
    t = load(argv[1])
    names = t.cols.names
    idx = list(range(len(t.rows)))
    if len(argv) > 2:
        sel = []
        for a in argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    k = int(p)
                except ValueError:
                    continue
                if 0 <= k < len(t.rows):
                    sel.append(k)
        if sel:
            idx = sel
    ranked = sorted(idx, key=lambda k: score(t, names, t.rows[k]))
    best = ranked[:5]
    gi = [names.index("Is_LM+"), names.index("Is_FE+")]
    print("Smelliest methods (row, Is_LM+, Is_FE+):")
    for k in best:
        r = t.rows[k]
        print(k, r[gi[0]], r[gi[1]])
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv)
