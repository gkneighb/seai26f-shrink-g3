import sys
import json

from ask1 import load, goal_indexes
from ask2 import num, feature_indexes, col_ranges, dist


def predict(header, rows, fi, rng, row, t, risk, k=5):
    c = sorted((dist(row, rows[n], fi, header, rng), n) for n in risk if n != t)[:k]
    if not c:
        return 0.0
    ws = [1.0 / (d + 1e-3) for d, _ in c]
    return sum(w * risk[n] for w, (_, n) in zip(ws, c)) / sum(ws)


def fmt(header, i, v):
    if header[i][:1].isupper():
        f = float(v)
        return int(f) if f == int(f) else f
    return v


def main():
    header, rows = load(sys.argv[1])
    t = int(sys.argv[2])
    gi = goal_indexes(header)
    fi = feature_indexes(header, gi)
    ri = header.index("RISKS-")
    risk = {}
    for n, r in enumerate(rows):
        v = num(r[ri]) if ri < len(r) else None
        if v is not None:
            risk[n] = v
    order = sorted(risk.values(), reverse=True)
    cut = max(1, len(order) // 4)
    thr = order[cut - 1]
    rng = col_ranges(rows, fi, header)
    base = list(rows[t])
    actual = risk.get(t)
    p0 = predict(header, rows, fi, rng, base, t, risk)
    print("Riskiest quarter = RISKS- >= %g (%d of %d plans). Row %d has RISKS-=%s, "
          "neighbour-predicted %.3f." % (thr, cut, len(order), t, actual, p0))

    def cost(i, new):
        old = base[i].strip()
        if header[i][:1].isupper():
            a, b = num(old), num(new)
            if a is None or b is None or i not in rng:
                return 1.0
            lo, hi = rng[i]
            return abs(a - b) / (hi - lo) if hi > lo else 0.0
        return 1.0

    opts = {}
    for i in fi:
        vals = set(r[i].strip() for r in rows if i < len(r) and r[i].strip() not in ("?", ""))
        res = []
        for v in vals:
            if v == base[i].strip():
                continue
            if header[i][:1].isupper() and num(v) is None:
                continue
            row = list(base)
            row[i] = v
            res.append((predict(header, rows, fi, rng, row, t, risk), cost(i, v), v))
        if res:
            opts[i] = res

    best = None
    for i, res in opts.items():
        for p, c, v in res:
            if p < thr and (best is None or (c, p) < best[0]):
                best = ((c, p), {i: v}, p)
    if best is None:
        cands = []
        for i, res in opts.items():
            res.sort()
            cands.append((i, res[:6]))
        for a in range(len(cands)):
            for b in range(a + 1, len(cands)):
                ia, ra = cands[a]
                ib, rb = cands[b]
                for _, ca, va in ra:
                    for _, cb, vb in rb:
                        row = list(base)
                        row[ia], row[ib] = va, vb
                        p = predict(header, rows, fi, rng, row, t, risk)
                        if p < thr:
                            c = ca + cb
                            if best is None or (c, p) < best[0]:
                                best = ((c, p), {ia: va, ib: vb}, p)
    changes = {}
    if best:
        for i, v in best[1].items():
            changes[header[i]] = fmt(header, i, v)
            print("Change %s from %s to %s" % (header[i], base[i].strip(), v))
        print("Predicted RISKS- after change: %.3f (below %g)." % (best[2], thr))
    else:
        print("No small change of one or two inputs gets this plan out of the riskiest quarter.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
