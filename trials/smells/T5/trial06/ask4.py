import sys
import bisect
from ezr import csv, Tbl


def run(path, only=None):
    src = csv(path)
    header = next(src)
    tbl = Tbl([header])
    seen = []      # (row, disty) of earlier rows
    hist = []      # sorted predictions made so far
    flagged = []
    k = 5
    window = 400
    for idx, row in enumerate(src):
        pred = None
        if len(seen) >= 10:
            cand = seen[-window:]
            ds = sorted(((tbl.distx(row, r), y) for r, y in cand),
                        key=lambda t: t[0])[:k]
            pred = sum(y for _, y in ds) / len(ds)
            if len(hist) >= 10:
                q = hist[max(0, int(0.25 * len(hist)) - 1)]
                if pred <= q:
                    flagged.append(idx)
            bisect.insort(hist, pred)
        # goals revealed after the decision
        tbl.add(row)
        try:
            y = tbl.disty(row)
            seen.append((row, y))
        except Exception:
            pass
    print("Flagged %d PRs/methods as likely worst offenders (rows): %s"
          % (len(flagged), flagged))
    import json
    print("RESULT " + json.dumps({"flagged": flagged}))


def main():
    run(sys.argv[1])


if __name__ == "__main__":
    main()
