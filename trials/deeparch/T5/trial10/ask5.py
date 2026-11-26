import sys
from ezr import Tbl, csv


def load(path):
    t = Tbl(csv(path))
    return t


def best_interval(vals, hit, total_hits, base):
    pts = sorted(set(v for v in vals if v != "?"))
    if len(pts) > 12:
        pts = [pts[int(k * (len(pts) - 1) / 11)] for k in range(12)]
        pts = sorted(set(pts))
    best = None
    n = len(vals)
    for i in range(len(pts)):
        for j in range(i, len(pts)):
            lo, hi = pts[i], pts[j]
            s = h = 0
            for v, x in zip(vals, hit):
                if v != "?" and lo <= v <= hi:
                    s += 1
                    h += x
            if s < 3:
                continue
            p = h / s
            r = h / max(total_hits, 1)
            sc = (p - base) * r ** 0.5
            if best is None or sc > best[0]:
                best = (sc, lo, hi, p, r, s)
    return best


def main():
    path = sys.argv[1]
    sel = [int(a) for a in sys.argv[2:]]
    t = load(path)
    rows = t.rows
    yc = t.cols.y[0].at
    ys = [r[yc] for r in rows]
    n = len(rows)
    if sel:
        chosen = set(i for i in sel if 0 <= i < n)
    else:
        order = sorted(range(n), key=lambda i: -ys[i])
        chosen = set(order[:max(1, n // 4)])
    hit = [1 if i in chosen else 0 for i in range(n)]
    th = sum(hit)
    base = th / n
    print("rows=%d expensive=%d (bill >= %.4g)" % (
        n, th, min(ys[i] for i in chosen)))
    res = []
    for c in t.cols.x:
        vals = [r[c.at] for r in rows]
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                   for v in vals if v != "?"):
            d = {}
            for v, h in zip(vals, hit):
                a = d.setdefault(v, [0, 0]); a[0] += 1; a[1] += h
            b = None
            for v, (s, h) in d.items():
                if s < 3:
                    continue
                sc = (h / s - base) * (h / max(th, 1)) ** 0.5
                if b is None or sc > b[0]:
                    b = (sc, v, v, h / s, h / max(th, 1), s)
        else:
            b = best_interval(vals, hit, th, base)
        if b and b[0] > 0:
            res.append((c.name,) + b)
    res.sort(key=lambda x: -x[1])
    out = []
    for name, sc, lo, hi, p, r, s in res[:6]:
        print("%-22s %s..%s  P(expensive)=%.2f covers %.0f%% of expensive "
              "(n=%d, base %.2f)" % (name, lo, hi, p, 100 * r, s, base))
        if lo == hi:
            out.append({"column": name, "value": lo})
        else:
            out.append({"column": name, "lo": lo, "hi": hi})
    import json
    print("RESULT " + json.dumps({"factors": out}))


if __name__ == "__main__":
    main()
