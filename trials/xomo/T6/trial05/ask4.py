import sys, json
from ezr import Tbl, csv


def labeled(t, r):
    return all(isinstance(r[c.at], (int, float)) for c in t.cols.y)


def main(path):
    src = list(csv(path))
    header, body = src[0], src[1:]
    t = Tbl([header])
    train = []
    flagged = []
    k, warm = 5, 8
    for i, row in enumerate(body):
        if len(train) >= warm:
            ys = [t.disty(r) for r in train]
            srt = sorted(ys)
            thr = srt[max(0, int(len(srt) * 0.25) - 1)]
            ds = sorted((t.distx(row, r), j) for j, r in enumerate(train))[:k]
            ws = [1.0 / (d + 1e-3) for d, _ in ds]
            pred = sum(w * ys[j] for w, (d, j) in zip(ws, ds)) / sum(ws)
            if pred <= thr:
                flagged.append(i)
        t.add(row)
        if labeled(t, row):
            train.append(row)
    print("Flagged %d of %d plans as likely top-quarter: %s"
          % (len(flagged), len(body), flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main(sys.argv[1])
