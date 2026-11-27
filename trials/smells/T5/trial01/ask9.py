import sys, json
from ezr import Tbl, csv


def strangest(tbl, k=5, only=None):
    mid = tbl.mids()
    idx = range(len(tbl.rows)) if only is None else only
    scored = []
    for i in idx:
        if 0 <= i < len(tbl.rows):
            scored.append((tbl.distx(tbl.rows[i], mid), i))
    scored.sort(key=lambda p: (-p[0], p[1]))
    return scored[:k]


def main(argv):
    tbl = Tbl(csv(argv[0]))
    only = [int(a) for a in argv[1:]] if len(argv) > 1 else None
    top = strangest(tbl, 5, only)
    print("Methods farthest (over the x columns) from the typical method:")
    for d, i in top:
        print("row %d distance %.3f" % (i, d))
    print("RESULT " + json.dumps({"strange": [i for _, i in top]}))


if __name__ == "__main__":
    main(sys.argv[1:])
