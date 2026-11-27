import sys
import json

from ask1 import load
from ask2 import num


def fmt(v):
    return int(v) if float(v).is_integer() else v


def analyse(header, rows):
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i, h in enumerate(header)
             if i not in goals and i not in ignore and h[:1].isupper()]
    y = []
    for r in rows:
        s = 0
        for g in goals:
            v = num(r[g]) if g < len(r) else None
            if v:
                s = 1
        y.append(s)
    n = len(rows)
    base = sum(y) / n if n else 0
    cands = []
    for i in feats:
        pairs = []
        for r, yy in zip(rows, y):
            v = num(r[i]) if i < len(r) else None
            if v is not None:
                pairs.append((v, yy))
        if len(pairs) < 5:
            continue
        vals = sorted(set(p[0] for p in pairs))
        if len(vals) < 2:
            continue
        lo_all, hi_all = vals[0], vals[-1]
        m = len(pairs)
        best = None

        def consider(sel, desc):
            nonlocal best
            cnt = sum(1 for v, _ in pairs if sel(v))
            if cnt < max(3, 0.02 * m) or cnt == m:
                return
            pos = sum(yy for v, yy in pairs if sel(v))
            p = pos / cnt
            sc = (p - base) * (cnt / m) ** 0.5
            if best is None or sc > best[0]:
                best = (sc, desc)

        if len(vals) <= 4:
            for v in vals:
                consider(lambda x, v=v: x == v,
                         {"column": header[i], "value": fmt(v)})
        if len(vals) > 2:
            if len(vals) > 30:
                ths = sorted(set(vals[int(q * (len(vals) - 1) / 30)]
                                 for q in range(1, 30)))
            else:
                ths = vals
            for t in ths:
                consider(lambda x, t=t: x >= t,
                         {"column": header[i], "lo": fmt(t), "hi": fmt(hi_all)})
                consider(lambda x, t=t: x <= t,
                         {"column": header[i], "lo": fmt(lo_all), "hi": fmt(t)})
        if best and best[0] > 0:
            cands.append(best)
    cands.sort(key=lambda c: -c[0])
    return cands[:6], base


def main():
    header, rows = load(sys.argv[1])
    top, base = analyse(header, rows)
    print(f"Base rate of smelly methods (either smell): {base:.3f}")
    print("Metrics that best separate smelly methods from the rest:")
    for sc, d in top:
        if "value" in d:
            print(f"- {d['column']} = {d['value']} (score {sc:.3f})")
        else:
            print(f"- {d['column']} in [{d['lo']}, {d['hi']}] (score {sc:.3f})")
    print("RESULT " + json.dumps({"factors": [d for _, d in top]}))


if __name__ == "__main__":
    main()
