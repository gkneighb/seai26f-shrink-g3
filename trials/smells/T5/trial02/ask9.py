import sys, json
from ezr import Tbl, csv, some, srand, the, show


def strangeness(tbl, sample):
    """Mean x-distance from each row to a sample of the other rows."""
    out = []
    for r in tbl.rows:
        d, n = 0.0, 0
        for s in sample:
            if s is r:
                continue
            d += tbl.distx(r, s)
            n += 1
        out.append(d / n if n else 0.0)
    return out


def main(argv):
    tbl = Tbl(csv(argv[1]))
    srand(the.seed)
    sample = some(tbl.rows, the.few)
    scores = strangeness(tbl, sample)
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    top = order[:5]
    print("Methods least like the rest of the codebase "
          "(mean distance over the x columns to a sample of %d rows):" % len(sample))
    for i in top:
        print("  row %d  strangeness %s" % (i, show(scores[i])))
    print("Rows far from everything else are candidates for generated "
          "or otherwise atypical code; review them first.")
    extra = []
    for a in argv[2:]:
        try:
            extra.append(int(a))
        except ValueError:
            pass
    for i in extra:
        if 0 <= i < len(scores):
            print("  requested row %d  strangeness %s" % (i, show(scores[i])))
    print("RESULT " + json.dumps({"strange": top}))


if __name__ == "__main__":
    main(sys.argv)
