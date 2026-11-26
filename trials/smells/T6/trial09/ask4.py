import sys, json
from ezr import Tbl, csv


def loss(t, row):
    vs = [row[y.at] for y in t.cols.y]
    if any(v == "?" for v in vs):
        return None
    return (sum((1 - v) ** 2 for v in vs) / len(vs)) ** 0.5


def predict(t, row, hist, k=7):
    ds = sorted(((t.distx(row, r), l) for r, l in hist),
                key=lambda p: p[0])[:k]
    ws = [(1.0 / (d + 0.05), l) for d, l in ds]
    tot = sum(w for w, _ in ws)
    return sum(w * l for w, l in ws) / tot


def run(path, minseen=8, window=400):
    rows = list(csv(path))
    t = Tbl([rows[0]])
    hist, losses, flagged = [], [], []
    for i, row in enumerate(rows[1:]):
        if len(hist) >= minseen:
            thr = sorted(losses)[len(losses) // 4]
            p = predict(t, row, hist[-window:])
            if p <= thr:
                flagged.append(i)
        t.add(row)
        l = loss(t, row)
        if l is not None:
            hist.append((row, l))
            losses.append(l)
    return flagged


def main(argv):
    flagged = run(argv[1])
    print("Flagged %d worst-offender methods as they arrived:" % len(flagged))
    print(" ".join(map(str, flagged)))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main(sys.argv)
