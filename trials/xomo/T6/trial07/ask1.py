import sys
from ezr import Tbl, csv


def load(path):
    return Tbl(csv(path))


def rank_rows(tbl):
    scored = []
    for i, r in enumerate(tbl.rows):
        scored.append((tbl.disty(r), i))
    scored.sort()
    return scored


def main(path, picks=None):
    tbl = load(path)
    scored = rank_rows(tbl)
    best = [i for _, i in scored[:5]]
    print("Top plans by distance to heaven over EFFORT-, MONTHS-, DEFECTS-, RISKS- (lower is better):")
    for d, i in scored[:5]:
        print("row %d  d2h=%.4f" % (i, d))
    import json
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
