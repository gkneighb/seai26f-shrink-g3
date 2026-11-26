import sys
import json
from ezr import Tbl, csv, Num, show


def load(path):
    return Tbl(csv(path))


def risk_index(tbl):
    return tbl.cols.names.index("RISKS-")


def predict(tbl, row, known, ri, k=5):
    ds = sorted(((tbl.distx(row, r), j) for j, r in enumerate(known)),
                key=lambda p: p[0])[:k]
    num = den = 0.0
    for d, j in ds:
        w = 1.0 / (d + 1e-3)
        num += w * known[j][ri]
        den += w
    return num / den if den else 0.0


def candidates(tbl, c, cur):
    vals = sorted(set(r[c.at] for r in tbl.rows if r[c.at] != "?"),
                  key=lambda v: (str(type(v)), v))
    if isinstance(c, Num) and len(vals) > 8:
        vals = sorted(set(vals[min(len(vals) - 1, len(vals) * q // 8)]
                          for q in range(9)))
    return [v for v in vals if v != cur]


def analyse(tbl, idx):
    ri = risk_index(tbl)
    row = tbl.rows[idx]
    allk = [r for r in tbl.rows if r[ri] != "?"]
    rs = sorted(r[ri] for r in allk)
    cut = int(len(rs) * 0.75)
    thr = rs[min(cut, len(rs) - 1)]
    known = [r for r in allk if r is not row]
    if len(known) > 1500:
        step = len(known) / 1500.0
        known = [known[int(i * step)] for i in range(1500)]
    cur_risk = row[ri]
    already_out = cur_risk != "?" and cur_risk < thr

    def pred(changes):
        t = list(row)
        for c, v in changes.items():
            t[c.at] = v
        return predict(tbl, t, known, ri)

    def cost(changes):
        return sum(c.dist(row[c.at], v) for c, v in changes.items())

    base = pred({})
    if already_out:
        return thr, cur_risk, base, {}, base, True
    singles = []
    percol = {}
    for c in tbl.cols.x:
        cands = candidates(tbl, c, row[c.at])
        percol[c] = cands
        for v in cands:
            ch = {c: v}
            singles.append((pred(ch), cost(ch), c, v))
    ok = [s for s in singles if s[0] < thr]
    if ok:
        p, cs, c, v = min(ok, key=lambda s: (s[1], s[0]))
        return thr, cur_risk, base, {c: v}, p, True
    bestcol = {}
    for p, cs, c, v in singles:
        if c not in bestcol or p < bestcol[c][0]:
            bestcol[c] = (p, v)
    top = sorted(bestcol, key=lambda c: bestcol[c][0])[:6]
    found = []
    for a in range(len(top)):
        for b in range(a + 1, len(top)):
            for va in percol[top[a]]:
                for vb in percol[top[b]]:
                    ch = {top[a]: va, top[b]: vb}
                    p = pred(ch)
                    if p < thr:
                        found.append((cost(ch), p, ch))
    if found:
        cs, p, ch = min(found, key=lambda t: (t[0], t[1]))
        return thr, cur_risk, base, ch, p, True
    ch = {}
    p = base
    for c in top[:3]:
        ch[c] = bestcol[c][1]
        p = pred(ch)
        if p < thr:
            return thr, cur_risk, base, ch, p, True
    return thr, cur_risk, base, ch, p, False


def main(argv):
    tbl = load(argv[1])
    idx = int(argv[2]) if len(argv) > 2 else 0
    thr, cur, base, ch, p, ok = analyse(tbl, idx)
    print("Row %d: RISKS- = %s; riskiest quarter starts at RISKS- >= %s."
          % (idx, show(cur), show(thr)))
    if not ch:
        print("No change needed: the plan is already outside the riskiest quarter."
              if ok else "No change found.")
    else:
        print("Smallest change recommended%s:" % ("" if ok else " (best effort)"))
        row = tbl.rows[idx]
        for c, v in ch.items():
            print("  - %s: %s -> %s" % (c.name, show(row[c.at]), show(v)))
        print("Predicted RISKS- after change: %s (threshold %s)"
              % (show(p), show(thr)))
    out = {c.name: v for c, v in ch.items()}
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    main(sys.argv)
