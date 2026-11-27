import sys, json
from ezr import Tbl, csv


def load(file):
    return Tbl(csv(file))


def rank(tbl, allowed=None):
    names = tbl.cols.names
    cols = tbl.cols.all
    gi = [i for i, n in enumerate(names) if n in ("Is_LM+", "Is_FE+")]
    hints = [c for c in cols if c.name in ("LOC_method", "CYCLO_method", "ATFD_method",
                                           "FDP_method", "MAXNESTING_method", "CINT_method",
                                           "CFNAMM_method", "FANOUT_method")]

    def num(v):
        return v if isinstance(v, (int, float)) and not isinstance(v, bool) else 0

    scored = []
    for n, row in enumerate(tbl.rows):
        if allowed is not None and n not in allowed:
            continue
        s = sum(num(row[i]) for i in gi)
        h = 0
        for c in hints:
            v = row[c.at]
            if v != "?":
                h += c.norm(v)
        scored.append((-s, -h, n))
    scored.sort()
    return scored


def main(argv):
    tbl = load(argv[1])
    allowed = None
    if len(argv) > 2:
        allowed = set()
        for a in argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    allowed.add(int(p))
                except ValueError:
                    pass
    scored = rank(tbl, allowed)
    best = [n for _, _, n in scored[:5]]
    print("Smelliest methods (row numbers, best first):")
    for s, h, n in scored[:5]:
        print("row %d: smell goals sum=%d, complexity hint=%.2f" % (n, -s, -h))
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv)
