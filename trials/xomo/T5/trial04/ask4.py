import sys
import json
from ezr import csv, Tbl


def run(path):
    src = csv(path)
    header = next(src)
    tbl = Tbl([header])
    hist = []
    flagged = []
    K = 5
    WINDOW = 300
    for idx, row in enumerate(src):
        pool = hist[-WINDOW:]
        if len(pool) >= 10:
            ys = [tbl.disty(r) for r in pool]
            srt = sorted(ys)
            thr = srt[int(0.25 * (len(srt) - 1))]
            ds = sorted((tbl.distx(row, r), y) for r, y in zip(pool, ys))
            near = ds[:K]
            pred = sum(y for _, y in near) / len(near)
            if pred <= thr:
                flagged.append(idx)
        tbl.add(row)
        hist.append(row)
    return flagged


def main():
    flagged = run(sys.argv[1])
    print("Flagged %d plans as likely top-quarter: %s" % (len(flagged), flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
