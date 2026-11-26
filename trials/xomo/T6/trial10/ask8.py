import sys, json
from ezr import Tbl, csv, Num

K = 5
SKIP = {"DATA", "KLOC"}


def predict(tbl, row, train, ri):
    ds = sorted((tbl.distx(row, r), j) for j, r in enumerate(train))[:K]
    ws = [1.0 / (d + 1e-3) for d, _ in ds]
    return sum(w * train[j][ri] for w, (_, j) in zip(ws, ds)) / sum(ws)


def main(path, rows_wanted=None):
    tbl = Tbl(csv(path))
    ri = tbl.cols.names.index("RISKS-")
    target = int(rows_wanted[0])
    row = tbl.rows[target]
    lab = [r for r in tbl.rows if r[ri] != "?"]
    rs = sorted(r[ri] for r in lab)
    cutoff = rs[int(0.75 * len(rs))] if rs else 0
    train = [r for i, r in enumerate(tbl.rows) if i != target and r[ri] != "?"]
    base = predict(tbl, row, train, ri)
    print("Riskiest quarter starts at RISKS- >= %s; this plan's predicted risk is %.3f"
          % (cutoff, base))

    cands = []  # (pred, dist, col, value)
    for c in tbl.cols.x:
        if c.name in SKIP:
            continue
        vals = {r[c.at] for r in tbl.rows if r[c.at] != "?"}
        if isinstance(c, Num):
            vals = {v for v in vals if isinstance(v, (int, float))}
        for v in vals:
            if v == row[c.at]:
                continue
            new = list(row)
            new[c.at] = v
            p = predict(tbl, new, train, ri)
            d = c.dist(row[c.at], v) if row[c.at] != "?" else 1
            cands.append((p, d, c, v))

    ok = [t for t in cands if t[0] < cutoff]
    best = None
    if ok:
        t = min(ok, key=lambda t: (t[1], t[0]))
        best = ([(t[2], t[3])], t[0])
    else:
        # try pairs from the best candidate per column
        percol = {}
        for t in cands:
            if t[2].at not in percol or t[0] < percol[t[2].at][0]:
                percol[t[2].at] = t
        top = sorted(percol.values(), key=lambda t: t[0])[:8]
        pairs = []
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                a, b = top[i], top[j]
                new = list(row)
                new[a[2].at] = a[3]
                new[b[2].at] = b[3]
                p = predict(tbl, new, train, ri)
                pairs.append((p, a[1] + b[1], [(a[2], a[3]), (b[2], b[3])]))
        good = [t for t in pairs if t[0] < cutoff]
        if good:
            t = min(good, key=lambda t: (t[1], t[0]))
            best = (t[2], t[0])
        elif pairs:
            t = min(pairs, key=lambda t: t[0])
            best = (t[2], t[0])
        elif cands:
            t = min(cands, key=lambda t: t[0])
            best = ([(t[2], t[3])], t[0])

    changes = {}
    if best:
        for c, v in best[0]:
            changes[c.name] = v
        print("Smallest change found: %s -> predicted risk %.3f (%s the riskiest quarter)"
              % (changes, best[1], "outside" if best[1] < cutoff else "still near"))
    else:
        print("No change found.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
