import sys, json
from ezr import csv, Tbl


def main(path):
    src = csv(path)
    header = next(src)
    t = Tbl([header])
    ys = [c.at for c in t.cols.y]
    hist = []      # (row, disty) of earlier rows, goals known
    ds = []
    flagged = []
    k, warm, cap = 7, 20, 600
    for i, row in enumerate(src):
        if len(hist) >= warm:
            srt = sorted(ds)
            thr = srt[len(srt) // 4]
            recent = hist[-cap:]
            near = sorted((t.distx(row, r), d) for r, d in recent)[:k]
            pred = sum(d for _, d in near) / len(near)
            if pred <= thr:
                flagged.append(i)
                print("flag row", i, "predicted d2h %.3f <= %.3f" % (pred, thr))
        t.add(row)
        if all(row[a] != "?" for a in ys):
            d = t.disty(row)
            hist.append((row, d))
            ds.append(d)
    print("Flagged %d rows as likely worst offenders" % len(flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main(sys.argv[1])
