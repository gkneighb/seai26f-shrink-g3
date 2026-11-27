import sys
from ezr import csv, Tbl, Num

HEUR = ["ATFD_method", "FDP_method", "LOC_method", "CYCLO_method",
        "CFNAMM_method", "CINT_method", "MAXNESTING_method", "NOLV_method"]


def score_rows(tbl):
    names = tbl.cols.names
    ys = [c.at for c in tbl.cols.y]
    hs = [tbl.cols.all[names.index(h)] for h in HEUR if h in names]
    out = []
    for i, r in enumerate(tbl.rows):
        lab = sum(r[a] for a in ys if isinstance(r[a], (int, float)))
        h = 0.0
        for c in hs:
            if isinstance(c, Num) and r[c.at] != "?":
                h += c.norm(r[c.at])
        out.append((lab, h, i))
    return out


def main(argv):
    tbl = Tbl(csv(argv[1]))
    allowed = None
    if len(argv) > 2:
        try:
            allowed = {int(x) for x in argv[2:]}
        except ValueError:
            allowed = None
    sc = score_rows(tbl)
    if allowed is not None:
        sc = [s for s in sc if s[2] in allowed]
    sc.sort(key=lambda s: (-s[0], -s[1], s[2]))
    top = sc[:5]
    print("Smelliest methods (row, smell labels, heuristic score):")
    for lab, h, i in top:
        print("row %d  labels=%s  heuristic=%.3f" % (i, lab, h))
    import json
    print("RESULT " + json.dumps({"best": [i for _, _, i in top]}))


if __name__ == "__main__":
    main(sys.argv)
