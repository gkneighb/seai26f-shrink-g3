import sys, json
from ezr import Tbl, csv, some, srand, the


def strange_rows(tbl, cands=None, k=5):
    rows = tbl.rows
    ref = some(rows, the.few)
    idx = range(len(rows)) if cands is None else cands
    scored = []
    for i in idx:
        r = rows[i]
        ds = [tbl.distx(r, o) for o in ref if o is not r]
        scored.append((-(sum(ds) / (len(ds) or 1)), i))
    scored.sort()
    return [(i, -s) for s, i in scored[:k]]


def main():
    file = sys.argv[1]
    cands = None
    if len(sys.argv) > 2:
        cands = [int(a) for a in sys.argv[2:]]
    srand(the.seed)
    tbl = Tbl(csv(file))
    if cands is not None:
        cands = [c for c in cands if 0 <= c < len(tbl.rows)]
    top = strange_rows(tbl, cands)
    print("Strangest methods (mean x-distance to the rest of the codebase):")
    for i, d in top:
        print("  row %d  distance %.3f" % (i, d))
    print("RESULT " + json.dumps({"strange": [i for i, _ in top]}))


if __name__ == "__main__":
    main()
