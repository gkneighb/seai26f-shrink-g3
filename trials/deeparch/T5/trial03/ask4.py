import sys, json
from ezr import csv, Cols


def load(path):
    rows = list(csv(path))
    return rows[0], rows[1:]


def stream(header, rows, k=5, warm=8):
    cols = Cols(header)
    xs = [c.at for c in cols.x]
    y = cols.y[0].at
    lo = {}
    hi = {}
    seen = []   # (xvec, yval)
    ys = []
    flagged = []
    for n, r in enumerate(rows):
        x = [r[a] for a in xs]
        if len(ys) >= warm:
            def d(p):
                s = 0
                for j, a in enumerate(xs):
                    u, v = x[j], p[0][j]
                    if u == "?" or v == "?":
                        s += 1
                        continue
                    rng = (hi[a] - lo[a]) or 1
                    s += ((u - v) / rng) ** 2
                return s
            near = sorted(seen, key=d)[:k]
            pred = sum(p[1] for p in near) / len(near)
            thr = sorted(ys)[max(0, len(ys) // 4)]
            if pred <= thr:
                flagged.append(n)
        # now learn from the row (goals revealed after decision)
        for j, a in enumerate(xs):
            v = x[j]
            if v == "?":
                continue
            lo[a] = min(lo.get(a, v), v)
            hi[a] = max(hi.get(a, v), v)
        if r[y] != "?":
            seen.append((x, r[y]))
            ys.append(r[y])
    return flagged


def main():
    header, rows = load(sys.argv[1])
    flagged = stream(header, rows)
    print("Flagged %d of %d configs as likely cheap (best quarter of Aws-theano-)."
          % (len(flagged), len(rows)))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
