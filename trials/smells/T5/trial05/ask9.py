import sys, json
from ezr import Tbl, csv, some, srand, the, rounded


def strange_scores(tbl, k=None):
    k = k or the.few
    srand(the.seed)
    rows = tbl.rows
    ref = some(rows, k)
    scores = []
    for r in rows:
        ds = [tbl.distx(r, o) for o in ref if o is not r]
        scores.append(sum(ds) / (len(ds) or 1))
    return scores


def main(argv):
    tbl = Tbl(csv(argv[0]))
    scores = strange_scores(tbl)
    cand = range(len(tbl.rows))
    if len(argv) > 1:
        want = [int(a) for a in argv[1:] if a.lstrip("-").isdigit()]
        want = [w for w in want if 0 <= w < len(tbl.rows)]
        if want:
            cand = want
    order = sorted(cand, key=lambda i: (-scores[i], i))[:5]
    print("Strangest methods (mean distance to a sample of the codebase,"
          " over the independent columns):")
    for i in order:
        print("  row %d  strangeness %s" % (i, rounded(scores[i], 3)))
    print("RESULT " + json.dumps({"strange": order}))


if __name__ == "__main__":
    main(sys.argv[1:])
