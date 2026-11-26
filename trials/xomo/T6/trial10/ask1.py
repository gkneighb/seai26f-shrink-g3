import sys
from ezr import Tbl, csv


def main(path, rows_wanted=None):
    tbl = Tbl(csv(path))
    ys = [(tbl.disty(r), i) for i, r in enumerate(tbl.rows)]
    ys.sort(key=lambda t: (t[0], t[1]))
    best = [i for _, i in ys[:5]]
    print("Top 5 rows by distance to heaven over EFFORT-, MONTHS-, DEFECTS-, RISKS-:")
    for d, i in ys[:5]:
        print("row %d  d2h=%.4f" % (i, d))
    print("RESULT " + __import__("json").dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
