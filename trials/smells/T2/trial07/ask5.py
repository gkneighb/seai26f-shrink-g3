import sys
import json

from ask1 import load, GOALS
from ask2 import to_num, is_missing


def f1(tp, n_sel, n_pos):
    if tp == 0 or n_sel == 0 or n_pos == 0:
        return 0.0
    p = tp / n_sel
    r = tp / n_pos
    return 2 * p * r / (p + r)


def analyse(path):
    header, rows = load(path)
    idx = {h: i for i, h in enumerate(header)}
    gidx = [idx[g] for g in GOALS if g in idx]
    ys = {}
    for k, r in enumerate(rows):
        vals = [r[j] if j < len(r) else "?" for j in gidx]
        if not gidx or any(is_missing(v) for v in vals):
            continue
        xs = [to_num(v) for v in vals]
        if any(v is None for v in xs):
            continue
        ys[k] = 1 if any(v > 0 for v in xs) else 0
    n_pos = sum(ys.values())
    n = len(ys)
    if n == 0 or n_pos == 0:
        print("No smelly methods found.")
        print("RESULT " + json.dumps({"factors": []}))
        return
    base = n_pos / n
    print("Labeled methods: %d, smelly (Is_LM+ or Is_FE+): %d (%.1f%%)" % (n, n_pos, 100 * base))
    cands = []
    for j, h in enumerate(header):
        if j in gidx or not h or not h[0].isupper() or h.endswith("X"):
            continue
        data = []
        for k, y in ys.items():
            r = rows[k]
            v = r[j] if j < len(r) else "?"
            if is_missing(v):
                continue
            x = to_num(v)
            if x is not None:
                data.append((x, y))
        if len(data) < 10:
            continue
        uniq = sorted(set(x for x, _ in data))
        if len(uniq) < 2:
            continue
        lo_all, hi_all = uniq[0], uniq[-1]
        if len(uniq) > 40:
            cuts = sorted(set(uniq[int(i * (len(uniq) - 1) / 40)] for i in range(41)))
        else:
            cuts = uniq
        best = None
        ranges = []
        for c in cuts:
            ranges.append((c, hi_all))
            ranges.append((lo_all, c))
            if len(uniq) <= 40:
                ranges.append((c, c))
        for a, b in ranges:
            if a <= lo_all and b >= hi_all:
                continue
            sel = [y for x, y in data if a <= x <= b]
            if not sel:
                continue
            tp = sum(sel)
            prec = tp / len(sel)
            if prec < base * 1.1:
                continue
            s = f1(tp, len(sel), sum(y for _, y in data))
            if best is None or s > best[0]:
                best = (s, a, b, prec, len(sel), tp)
        if best:
            cands.append((best, h, len(uniq)))
    cands.sort(key=lambda t: t[0][0], reverse=True)
    top = cands[:6]
    factors = []
    print("Metrics that best separate smelly methods (range, smelly rate inside range vs base %.2f):" % base)
    for (s, a, b, prec, cnt, tp), h, nu in top:
        def fmt(v):
            return int(v) if float(v).is_integer() else round(v, 4)
        a2, b2 = fmt(a), fmt(b)
        if a == b:
            factors.append({"column": h, "value": a2})
            print("  %s = %s: smelly rate %.2f (%d methods)" % (h, a2, prec, cnt))
        else:
            factors.append({"column": h, "lo": a2, "hi": b2})
            print("  %s in [%s, %s]: smelly rate %.2f (%d methods)" % (h, a2, b2, prec, cnt))
    print("RESULT " + json.dumps({"factors": factors}))


def main():
    if len(sys.argv) < 2:
        print("usage: script <csv> [row numbers]")
        return
    analyse(sys.argv[1])


if __name__ == "__main__":
    main()
