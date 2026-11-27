import sys, json
from ezr import Tbl, csv


def strangeness(tbl):
    mid = tbl.mids()
    return [tbl.distx(r, mid) for r in tbl.rows]


def main(argv):
    tbl = Tbl(csv(argv[1]))
    d = strangeness(tbl)
    order = sorted(range(len(d)), key=lambda i: -d[i])
    top = order[:5]
    names = tbl.cols.names
    gi = [c.at for c in tbl.cols.y]
    print("Methods farthest from the 'typical' method (centroid distance over "
          "the non-goal columns); unusual shape may hint at generated code.")
    for i in top:
        r = tbl.rows[i]
        goals = ", ".join("%s=%s" % (names[g], r[g]) for g in gi)
        print("row %d  distance %.3f  LOC=%s CYCLO=%s  %s" % (
            i, d[i], r[names.index("LOC_method")],
            r[names.index("CYCLO_method")], goals))
    for a in argv[2:]:
        try:
            i = int(a)
            print("row %d  distance %.3f" % (i, d[i]))
        except (ValueError, IndexError):
            pass
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main(sys.argv)
