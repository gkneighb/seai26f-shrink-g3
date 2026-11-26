import sys, json
from ezr import csv, Tbl


def main(argv):
    full = Tbl(csv(argv[0]))
    yat = [c.at for c in full.cols.y]
    idx = {id(r): i for i, r in enumerate(full.rows)}
    if len(argv) > 1:
        keep = {int(a) for a in argv[1:]}
        cand = [r for i, r in enumerate(full.rows) if i in keep]
    else:
        cand = list(full.rows)
    # rows whose goal is missing are not usable for ranking by goal
    pool = [r for r in cand if all(r[a] != "?" for a in yat)]
    tbl = full.clone(pool)
    lab = tbl.acquirer(12)
    labelled = [idx[id(r)] for r in lab]
    picks = [idx[id(r)] for r in sorted(lab, key=tbl.Y())]
    print("Twelve training runs chosen by active learning (only %d rows' bills were looked at):"
          % len(labelled))
    names = full.cols.names
    for i in picks:
        r = full.rows[i]
        print("row %d: bill=%s | %s" % (
            i, r[yat[0]],
            ", ".join("%s=%s" % (names[c.at], r[c.at]) for c in full.cols.x)))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1:])
