import sys, json
from ezr import csv, Tbl, keysort


def run(file):
    src = csv(file)
    header = next(src)
    tbl = Tbl([header])
    tbl.cols.x = [c for c in tbl.cols.x if c.name != "DATA"]
    flagged = []
    seen = []
    k, warm = 5, 10
    for idx, row in enumerate(src):
        if len(seen) >= warm:
            ds = [tbl.disty(r) for r in seen]
            srt = sorted(ds)
            thr = srt[int(0.3 * (len(srt) - 1))]
            near = sorted(range(len(seen)),
                          key=lambda j: tbl.distx(row, seen[j]))[:k]
            pred = sum(ds[j] for j in near) / len(near)
            if pred <= thr:
                flagged.append(idx)
        tbl.add(row)
        seen.append(row)
    return flagged


def main():
    flagged = run(sys.argv[1])
    print("flagged %d rows as likely top-quarter plans" % len(flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
