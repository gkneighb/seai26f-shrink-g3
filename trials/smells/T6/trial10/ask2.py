import sys, json
from ezr import Tbl, csv, some, srand


def load(path):
    return Tbl(csv(path))


def is_missing(r, ys):
    return all(r[c.at] == "?" for c in ys)


def val(v):
    if v == "?":
        return None
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if isinstance(v, (int, float)):
        return float(v)
    return None


def guess(t, targets, train, k=15, cap=1500):
    ys = t.cols.y
    srand(1234567891)
    pool = some(train, cap) if len(train) > cap else train
    out = {}
    for i in targets:
        row = t.rows[i]
        entry = {}
        if not pool:
            for c in ys:
                entry[c.name] = 0
            out[str(i)] = entry
            continue
        ds = sorted(((t.distx(row, r), j) for j, r in enumerate(pool)),
                    key=lambda p: p[0])[:k]
        for c in ys:
            num = den = 0.0
            for d, j in ds:
                v = val(pool[j][c.at])
                if v is None:
                    continue
                w = 1.0 / (d + 0.05)
                num += w * v
                den += w
            entry[c.name] = round(num / den, 4) if den else 0
        out[str(i)] = entry
    return out


def main():
    path = sys.argv[1]
    t = load(path)
    ys = t.cols.y
    args = [int(a) for a in sys.argv[2:] if a.strip().lstrip("-").isdigit()]
    args = [a for a in args if 0 <= a < len(t.rows)]
    if args:
        targets = args
    else:
        targets = [i for i, r in enumerate(t.rows) if is_missing(r, ys)]
    ts = set(targets)
    train = [r for i, r in enumerate(t.rows)
             if i not in ts and not any(r[c.at] == "?" for c in ys)]
    g = guess(t, targets, train)
    print("Estimated chance (0..1) that each new method has the smell:")
    for i in targets:
        print(" row %d: %s" % (i, g[str(i)]))
    print("RESULT " + json.dumps({"guesses": g}))


if __name__ == "__main__":
    main()
