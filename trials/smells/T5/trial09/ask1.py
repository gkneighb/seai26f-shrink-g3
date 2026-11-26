import sys
from ezr import Tbl, csv


def main(path, subset=None):
    tbl = Tbl(csv(path))
    idx = list(range(len(tbl.rows)))
    if subset:
        idx = [i for i in subset if 0 <= i < len(tbl.rows)]
    # both goals are maximised; disty is the gap to heaven (0 = best)
    scored = sorted(idx, key=lambda i: tbl.disty(tbl.rows[i]))
    top = scored[:5]
    names = tbl.cols.names
    gat = [c.at for c in tbl.cols.y]
    print("Smelliest methods (rows numbered from 0), best first:")
    for i in top:
        r = tbl.rows[i]
        print("row %d: d2h=%.3f %s" % (
            i, tbl.disty(r),
            " ".join("%s=%s" % (names[a], r[a]) for a in gat)))
    import json
    print("RESULT " + json.dumps({"best": top}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: script.py data.csv [row numbers]")
    sub = [int(a) for a in sys.argv[2:]] or None
    main(sys.argv[1], sub)
