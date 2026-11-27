import sys, json
from ezr import Tbl, csv


def known(t, row):
    return all(row[c.at] != "?" for c in t.cols.y)


def main(path, args):
    src = csv(path)
    header = next(src)
    t = Tbl([header])
    hist = []
    flagged = []
    k = 5
    warm = 12
    for i, row in enumerate(src):
        if len(hist) >= warm:
            ys = [t.disty(r) for r in hist]
            srt = sorted(ys)
            thr = srt[int(0.3 * (len(srt) - 1))]
            ds = sorted((t.distx(row, r), j) for j, r in enumerate(hist))[:k]
            ws = [1.0 / (d + 1e-3) for d, _ in ds]
            pred = sum(w * ys[j] for w, (_, j) in zip(ws, ds)) / sum(ws)
            if pred <= thr:
                flagged.append(i)
        t.add(row)
        if known(t, row):
            hist.append(row)
    print("Flagged %d plans as likely top-quarter when they arrived:" % len(flagged))
    print(flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
