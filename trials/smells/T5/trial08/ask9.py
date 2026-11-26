import sys, json
from ezr import Tbl, csv, some, the


def strangeness(tbl, sample, row):
    ds = [tbl.distx(row, s) for s in sample if s is not row]
    return sum(ds) / len(ds) if ds else 0.0


def main(file, only=None):
    tbl = Tbl(csv(file))
    rows = tbl.rows
    sample = some(rows, the.few)
    idx = range(len(rows)) if not only else [i for i in only if 0 <= i < len(rows)]
    scored = [(strangeness(tbl, sample, rows[i]), i) for i in idx]
    scored.sort(key=lambda p: (-p[0], p[1]))
    top = scored[:5]
    print("Strangest methods (mean distance to a sample of the codebase, "
          "over the independent columns):")
    for s, i in top:
        print("  row %d  strangeness %.3f" % (i, s))
    print("RESULT " + json.dumps({"strange": [i for _, i in top]}))


if __name__ == "__main__":
    only = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    main(sys.argv[1], only)
