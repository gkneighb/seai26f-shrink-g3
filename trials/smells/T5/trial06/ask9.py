import sys, json
from ezr import csv, Tbl, some, srand, the, show


def strangeness(tbl, idxs, k=48):
    """Mean x-distance from each row to a fixed random sample of rows."""
    srand(the.seed)
    rows = tbl.rows
    ref = some(list(range(len(rows))), k)
    out = {}
    for i in idxs:
        ds = [tbl.distx(rows[i], rows[j]) for j in ref if j != i]
        out[i] = sum(ds) / max(1, len(ds))
    return out


def main(file, picks=None):
    tbl = Tbl(csv(file))
    n = len(tbl.rows)
    idxs = [p for p in picks if 0 <= p < n] if picks else list(range(n))
    s = strangeness(tbl, idxs)
    order = sorted(idxs, key=lambda i: (-s[i], i))
    top = order[:5]
    print("Methods least like the rest of the codebase (mean distance over x columns):")
    for i in top:
        print("  row %d  strangeness %s" % (i, show(s[i])))
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    picks = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    main(sys.argv[1], picks)
