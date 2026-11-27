import sys
from ezr import Tbl, csv, some, keysort, srand, the, show


def strangeness(tbl, sample_size):
    rows = tbl.rows
    ref = some(rows, sample_size)
    scores = []
    for r in rows:
        ds = [tbl.distx(r, o) for o in ref if o is not r]
        scores.append(sum(ds) / len(ds) if ds else 0.0)
    return scores


def main(file, picks):
    srand(the.seed)
    tbl = Tbl(csv(file))
    scores = strangeness(tbl, min(the.few, 64))
    order = keysort(range(len(scores)), lambda i: -scores[i])
    top = order[:5]
    print("Strangest methods (mean x-distance to a sample of the codebase; higher = more unlike the rest):")
    for i in top:
        print("  row %d  score %s" % (i, show(scores[i])))
    if picks:
        print("Requested rows:")
        for i in picks:
            if 0 <= i < len(scores):
                print("  row %d  score %s" % (i, show(scores[i])))
    print('RESULT {"strange": [%s]}' % ", ".join(str(i) for i in top))


if __name__ == "__main__":
    picks = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    main(sys.argv[1], picks)
