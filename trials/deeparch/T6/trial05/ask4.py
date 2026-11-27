import sys, json
from ezr import csv, Tbl


def run(path, k=5, warm=8, q=0.25):
    src = list(csv(path))
    tbl = Tbl([src[0]])
    gi = tbl.cols.y[0].at
    past = []      # labelled rows seen so far
    flagged = []
    for i, row in enumerate(src[1:]):
        if len(past) >= warm:
            ys = sorted(r[gi] for r in past)
            thr = ys[int(q * len(ys))]
            ds = sorted(((tbl.distx(row, t), j) for j, t in enumerate(past)))
            num = den = 0.0
            for d, j in ds[:k]:
                w = 1.0 / (d + 1e-3)
                num += w * past[j][gi]
                den += w
            pred = num / den if den else thr + 1
            if pred <= thr:
                flagged.append(i)
        tbl.add(row)
        if row[gi] != "?":
            past.append(row)
    return flagged


def main(argv):
    flagged = run(argv[0])
    print("Flagged %d configs as likely cheap (predicted bill in best quarter "
          "of those seen so far): %s" % (len(flagged), flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main(sys.argv[1:])
