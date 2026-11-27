import sys, json
from bisect import insort
from ezr import csv, Tbl


def run(file):
    src = csv(file)
    header = next(src)
    tbl = Tbl([header])
    seen = []      # (row, disty at arrival)
    ys = []        # sorted disty values
    flagged = []
    k, warm, cap = 5, 12, 400
    for idx, row in enumerate(src):
        if len(seen) >= warm:
            pool = seen[-cap:]
            ds = sorted((tbl.distx(row, r), y) for r, y in pool)
            nn = ds[:k]
            pred = sum(y for _, y in nn) / len(nn)
            thr = ys[max(0, int(len(ys) * 0.25) - 1)]
            if pred <= thr:
                flagged.append(idx)
        tbl.add(row)
        try:
            y = tbl.disty(row)
        except Exception:
            continue
        seen.append((row, y))
        insort(ys, y)
    return flagged


def main():
    flagged = run(sys.argv[1])
    print("Flagged %d rows as likely top-quarter plans." % len(flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
