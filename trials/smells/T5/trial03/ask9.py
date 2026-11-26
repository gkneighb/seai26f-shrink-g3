import sys, json
from ezr import Tbl, csv


def strangeness(tbl):
    mid = tbl.mids()
    return [tbl.distx(r, mid) for r in tbl.rows]


def main(argv):
    path = argv[1]
    tbl = Tbl(csv(path))
    d = strangeness(tbl)
    order = sorted(range(len(d)), key=lambda i: (-d[i], i))
    top = order[:5]
    print("Methods farthest from the codebase's typical (centroid) method,")
    print("measured over the non-goal columns (possible generated/odd code):")
    for i in top:
        print("  row %d  distance %.4f" % (i, d[i]))
    extra = [int(a) for a in argv[2:] if a.lstrip("-").isdigit()]
    for i in extra:
        if 0 <= i < len(d):
            print("  requested row %d  distance %.4f  rank %d"
                  % (i, d[i], order.index(i) + 1))
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main(sys.argv)
