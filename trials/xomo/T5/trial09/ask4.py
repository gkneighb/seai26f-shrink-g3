import sys
import json
from ezr import csv, Tbl, shuffle


def run(path):
    src = csv(path)
    header = next(src)
    tbl = Tbl([header])
    tbl.cols.x = [c for c in tbl.cols.x if c.name != "DATA"]
    hist = []   # (row, disty at arrival)
    flagged = []
    k = 5
    for idx, row in enumerate(src):
        if len(hist) >= 12:
            ds = sorted(hist[j][1] for j in range(len(hist)))
            thr = ds[int(0.25 * (len(ds) - 1))]
            near = sorted(((tbl.distx(row, h[0]), h[1]) for h in hist),
                          key=lambda t: t[0])[:k]
            pred = sum(t[1] for t in near) / len(near)
            if pred <= thr * 1.05:
                flagged.append(idx)
        tbl.add(row)
        hist.append((row, tbl.disty(row)))
    return flagged


def main():
    flagged = run(sys.argv[1])
    print("Flagged %d rows as likely top-quarter plans: %s" % (len(flagged), flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
