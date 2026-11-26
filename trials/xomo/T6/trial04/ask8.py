import sys, json
from itertools import combinations
from ezr import Tbl, csv, show

K = 5


def predict(t, row, lab, ri):
    near = sorted((t.distx(row, r), j) for j, r in lab)[:K]
    ws = [1.0 / (d + 1e-6) for d, _ in near]
    return sum(w * t.rows[j][ri] for w, (_, j) in zip(ws, near)) / sum(ws)


def cand_values(c, rows):
    vals = sorted(set(r[c.at] for r in rows if r[c.at] != "?"), key=str)
    if len(vals) > 8:
        vals = [vals[int(i * (len(vals) - 1) / 7)] for i in range(8)]
    return vals


def main(path, idx):
    t = Tbl(csv(path))
    ri = t.cols.names.index("RISKS-")
    known = sorted(r[ri] for r in t.rows if r[ri] != "?")
    thr = known[int(len(known) * 0.75)]
    row = t.rows[idx]
    lab = [(j, r) for j, r in enumerate(t.rows) if j != idx and r[ri] != "?"]
    cur = row[ri]
    if cur != "?" and cur < thr:
        print("Row %d is not in the riskiest quarter (RISKS-=%s < %s). No change needed."
              % (idx, show(cur), show(thr)))
        print("RESULT " + json.dumps({"changes": {}}))
        return
    base = predict(t, row, lab, ri)
    print("Row %d: RISKS-=%s; riskiest-quarter threshold %s; model estimate %s"
          % (idx, show(cur), show(thr), show(base)))

    def trial(chg):
        r = list(row)
        for c, v in chg.items():
            r[c.at] = v
        return predict(t, r, lab, ri)

    def cost(chg):
        return sum(c.dist(row[c.at], v) for c, v in chg.items())

    cands = {}
    for c in t.cols.x:
        opts = []
        for v in cand_values(c, t.rows):
            if v != row[c.at]:
                opts.append((trial({c: v}), v))
        opts.sort(key=lambda a: a[0])
        cands[c] = opts
    best = None
    for c, opts in cands.items():
        for p, v in opts:
            if p < thr:
                ch = {c: v}
                k = (cost(ch), p)
                if best is None or k < best[0]:
                    best = (k, ch)
    if best is None:
        cols = sorted([c for c in cands if cands[c]],
                      key=lambda c: cands[c][0][0])[:8]
        for a, b in combinations(cols, 2):
            for _, va in cands[a][:4]:
                for _, vb in cands[b][:4]:
                    ch = {a: va, b: vb}
                    p = trial(ch)
                    if p < thr:
                        k = (cost(ch), p)
                        if best is None or k < best[0]:
                            best = (k, ch)
    if best is None:
        ch, p = {}, base
        for _ in range(len(t.cols.x)):
            step = None
            for c in cands:
                if c in ch:
                    continue
                for v in cand_values(c, t.rows):
                    if v == row[c.at]:
                        continue
                    q = trial({**ch, c: v})
                    if step is None or q < step[0]:
                        step = (q, c, v)
            if step is None:
                break
            p = step[0]
            ch[step[1]] = step[2]
            if p < thr:
                break
        best = ((cost(ch), p), ch)
    ch = best[1]
    print("Smallest recommended change (estimated RISKS- after: %s):" % show(trial(ch)))
    out = {}
    for c, v in ch.items():
        print("  %s: %s -> %s" % (c.name, show(row[c.at]), show(v)))
        out[c.name] = v
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
