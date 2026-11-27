import sys, json
from ezr import Tbl, csv


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def main(path, picks):
    tbl = Tbl(csv(path))
    ycol = tbl.cols.y[0]
    xs = [c.at for c in tbl.cols.x]
    names = tbl.cols.names
    t = int(picks[0])
    rows = tbl.rows
    lab = [(i, r) for i, r in enumerate(rows) if is_num(r[ycol.at])]
    ys = sorted(r[ycol.at] for _, r in lab)
    med = ys[len(ys) // 2]
    row = rows[t]
    yt = row[ycol.at]
    rng = {}
    for c in xs:
        v = [r[c] for r in rows if is_num(r[c])]
        rng[c] = (max(v) - min(v)) or 1.0 if v else 1.0

    def gap(c, a, b):
        if a == b:
            return 0.0
        if is_num(a) and is_num(b):
            return abs(a - b) / rng[c]
        return 1.0

    def dist(a, b):
        return sum(gap(c, a[c], b[c]) ** 2 for c in xs) ** 0.5

    pool = [r for i, r in lab if i != t]

    def pred(cfg, k=3):
        near = sorted(pool, key=lambda r: dist(cfg, r))[:k]
        ws = [(1.0 / (dist(cfg, r) + 1e-3), r[ycol.at]) for r in near]
        return sum(w * y for w, y in ws) / sum(w for w, _ in ws)

    print("Row %d bill=%s; typical (median) bill=%.4g" % (t, yt, med))
    if is_num(yt) and yt <= med:
        print("Already at or under the typical bill; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    vals = {}
    for c in xs:
        d = sorted(set(r[c] for r in rows if r[c] != "?"), key=str)
        if len(d) > 16 and all(is_num(v) for v in d):
            d = sorted(set(d[int(i * (len(d) - 1) / 15)] for i in range(16)))
        vals[c] = [v for v in d if v != row[c]]

    def make(ch):
        cfg = list(row)
        for c, v in ch.items():
            cfg[c] = v
        return cfg

    best = None
    for c in xs:
        for v in vals[c]:
            p = pred(make({c: v}))
            if p < med:
                cost = gap(c, row[c], v)
                if best is None or cost < best[0]:
                    best = (cost, {c: v}, p)
    if best is None:
        for i, c1 in enumerate(xs):
            for c2 in xs[i + 1:]:
                for v1 in vals[c1]:
                    for v2 in vals[c2]:
                        ch = {c1: v1, c2: v2}
                        p = pred(make(ch))
                        if p < med:
                            cost = gap(c1, row[c1], v1) + gap(c2, row[c2], v2)
                            if best is None or cost < best[0]:
                                best = (cost, ch, p)
    if best is None:
        good = [r for r in pool if r[ycol.at] < med]
        if good:
            g = min(good, key=lambda r: dist(row, r))
            ch = {c: g[c] for c in xs if g[c] != row[c]}
            best = (0, ch, g[ycol.at])
    if best is None:
        print("No change found.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    ch = {names[c]: v for c, v in best[1].items()}
    print("Smallest change found (estimated bill %.4g, under %.4g):" % (best[2], med))
    for c, v in best[1].items():
        print("%s: %s -> %s" % (names[c], row[c], v))
    print("RESULT " + json.dumps({"changes": ch}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
