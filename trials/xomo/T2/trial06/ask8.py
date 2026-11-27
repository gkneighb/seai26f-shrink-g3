import sys
import json
import math

from ask1 import load, goal_columns, to_num
from ask2 import input_columns, cell


def analyse(path, row, k=5):
    header, rows = load(path)
    names = [h.strip() for h in header]
    goals = goal_columns(header)
    ins = input_columns(header, goals)
    ri = names.index("RISKS-")
    risk = {}
    for idx, r in enumerate(rows):
        v = to_num(cell(r, ri))
        if v is not None:
            risk[idx] = v
    desc = sorted(risk.values(), reverse=True)
    nq = max(1, int(round(len(desc) / 4.0)))
    cutoff = desc[nq - 1]

    lo, hi = {}, {}
    for i, isnum in ins:
        if isnum:
            vs = [to_num(cell(r, i)) for r in rows]
            vs = [v for v in vs if v is not None]
            if vs:
                lo[i], hi[i] = min(vs), max(vs)

    def parse(c, isnum):
        if c in ("?", ""):
            return None
        return to_num(c) if isnum else c

    def term(i, isnum, x, y):
        if x is None or y is None:
            return 1.0
        if isnum:
            span = hi.get(i, 0) - lo.get(i, 0)
            return ((x - y) / span) ** 2 if span else 0.0
        return 0.0 if x == y else 1.0

    tgt = [parse(cell(rows[row], i), n) for i, n in ins]
    train = [idx for idx in risk if idx != row]
    X = {idx: [parse(cell(rows[idx], i), n) for i, n in ins] for idx in train}
    D = {}
    S = {}
    for idx in train:
        t = [term(i, n, tgt[j], X[idx][j]) for j, (i, n) in enumerate(ins)]
        D[idx] = t
        S[idx] = sum(t)

    def pred(changes):
        # changes: {j: newvalue}
        ds = []
        for idx in train:
            d = S[idx]
            for j, v in changes.items():
                i, n = ins[j]
                d += term(i, n, v, X[idx][j]) - D[idx][j]
            ds.append((d, idx))
        ds.sort()
        near = ds[:k]
        ws = [1.0 / (math.sqrt(max(d, 0)) + 1e-6) for d, _ in near]
        return sum(w * risk[idx] for w, (_, idx) in zip(ws, near)) / sum(ws)

    def cost(j, v):
        i, n = ins[j]
        if not n:
            return 1.0
        old = tgt[j]
        span = hi.get(i, 0) - lo.get(i, 0)
        if old is None:
            return 1.0
        return abs(v - old) / span if span else 0.0

    cands = []
    for j, (i, n) in enumerate(ins):
        vals = [x[j] for x in X.values() if x[j] is not None]
        if not vals:
            continue
        ds = sorted(set(vals))
        if n and len(ds) > 8:
            s = sorted(vals)
            ds = sorted({s[int((len(s) - 1) * q / 10.0)] for q in range(11)})
        for v in ds:
            if v != tgt[j]:
                cands.append((j, v))

    base = pred({})
    singles = []
    for j, v in cands:
        p = pred({j: v})
        singles.append((p, cost(j, v), j, v))
    good = [s for s in singles if s[0] < cutoff]
    if good:
        good.sort(key=lambda t: (t[1], t[0]))
        best = good[0]
        ch = {best[2]: best[3]}
        return header, ins, cutoff, base, best[0], ch, tgt, cost
    # try pairs among the most promising singles
    top = sorted(singles, key=lambda t: t[0])[:20]
    pairs = []
    for a in range(len(top)):
        for b in range(a + 1, len(top)):
            if top[a][2] == top[b][2]:
                continue
            ch = {top[a][2]: top[a][3], top[b][2]: top[b][3]}
            p = pred(ch)
            pairs.append((p, top[a][1] + top[b][1], ch))
    good = [p for p in pairs if p[0] < cutoff]
    if good:
        good.sort(key=lambda t: (t[1], t[0]))
        return header, ins, cutoff, base, good[0][0], good[0][2], tgt, cost
    allc = pairs + [(s[0], s[1], {s[2]: s[3]}) for s in singles]
    if allc:
        b = min(allc, key=lambda t: t[0])
        return header, ins, cutoff, base, b[0], b[2], tgt, cost
    return header, ins, cutoff, base, base, {}, tgt, cost


def fmt(v):
    return "%g" % v if isinstance(v, float) else str(v)


def main():
    if len(sys.argv) < 3:
        print("usage: script.py <csv> row")
        return
    row = int(sys.argv[2])
    header, ins, cutoff, base, newp, ch, tgt, cost = analyse(sys.argv[1], row)
    out = {}
    print("Riskiest quarter starts at RISKS- >= %g." % cutoff)
    print("Estimated RISKS- for row %d (from similar plans): %.3f" % (row, base))
    if not ch:
        print("No change found.")
    else:
        print("Smallest change found:")
        for j, v in ch.items():
            i, n = ins[j]
            name = header[i].strip()
            out[name] = v
            print("  %s: %s -> %s" % (name, "?" if tgt[j] is None else fmt(tgt[j]), fmt(v)))
        print("Estimated RISKS- after the change: %.3f (%s the cutoff)"
              % (newp, "below" if newp < cutoff else "still not below"))
    print("RESULT " + json.dumps({"changes": out}))


if __name__ == "__main__":
    main()
