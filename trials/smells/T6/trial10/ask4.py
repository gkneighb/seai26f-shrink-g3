import sys, json
from ezr import csv, Cols


def num(v):
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if isinstance(v, (int, float)):
        return float(v)
    return None


def score(row, ys):
    vals = [num(row[c.at]) for c in ys]
    if any(v is None for v in vals):
        return None
    return sum(vals) / len(vals)


def dist(a, b, xs, lo, hi):
    d = 0.0
    for j in xs:
        x, y = a[j], b[j]
        if x == "?" or y == "?":
            d += 1
            continue
        nx, ny = num(x), num(y)
        if nx is not None and ny is not None and not (
                isinstance(x, str) or isinstance(y, str)):
            r = hi[j] - lo[j]
            d += abs(nx - ny) / r if r > 0 else 0
        else:
            d += 0 if x == y else 1
    return d / max(1, len(xs))


def run(path, k=10, warm=20, window=400):
    it = csv(path)
    cols = Cols(next(it))
    ys = cols.y
    xs = [c.at for c in cols.x]
    lo, hi = {}, {}
    hist = []      # (row, score)
    preds = []
    flagged = []
    for i, row in enumerate(it):
        pred = None
        if len(hist) >= warm:
            recent = hist[-window:]
            ds = sorted(((dist(row, r, xs, lo, hi), s) for r, s in recent),
                        key=lambda p: p[0])[:k]
            wn = wd = 0.0
            for d, s in ds:
                w = 1.0 / (d + 0.05)
                wn += w * s
                wd += w
            pred = wn / wd if wd else 0.0
            if preds:
                sp = sorted(preds)
                q = sp[min(len(sp) - 1, int(0.75 * len(sp)))]
                if pred > 0 and pred >= q:
                    flagged.append(i)
            preds.append(pred)
        # now the row's goals arrive
        for j in xs:
            v = num(row[j]) if not isinstance(row[j], str) else None
            if v is not None:
                lo[j] = min(lo.get(j, v), v)
                hi[j] = max(hi.get(j, v), v)
        s = score(row, ys)
        if s is not None:
            hist.append((row, s))
    return flagged


def main():
    flagged = run(sys.argv[1])
    print("Flagged %d likely-worst methods as they arrived:" % len(flagged))
    print(" rows: %s" % flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
