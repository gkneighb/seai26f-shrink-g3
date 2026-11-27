import sys, json
from ezr import Tbl, csv

K = 5
MIN_HIST = 8
FRAC = 0.4


def known(t, row):
    return all(row[c.at] != "?" for c in t.cols.y)


def main(path):
    src = csv(path)
    header = next(src)
    t = Tbl([header])
    flagged = []
    hist = []  # rows with known goals that arrived earlier
    for i, row in enumerate(src):
        if len(hist) >= MIN_HIST:
            scores = [(t.disty(r), r) for r in hist]
            ys = sorted(s for s, _ in scores)
            thr = ys[max(0, len(ys) // 4 - 1)]
            ds = sorted(((t.distx(row, r), s <= thr)
                         for s, r in scores), key=lambda a: a[0])[:K]
            ws = [(1.0 / (d + 1e-3), g) for d, g in ds]
            tot = sum(w for w, _ in ws)
            p = sum(w for w, g in ws if g) / tot
            if p >= FRAC:
                flagged.append(i)
                print("Row %d: looks like one of the best (score %.2f)" % (i, p))
        # now the row has arrived: learn from it
        t.add(row)
        if known(t, row):
            hist.append(row)
    print("Flagged %d rows as likely best-quarter plans." % len(flagged))
    return flagged


if __name__ == "__main__":
    f = main(sys.argv[1])
    print("RESULT " + json.dumps({"flagged": f}))
