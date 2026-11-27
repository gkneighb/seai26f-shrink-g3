import sys, json
from ezr import csv, Tbl


def load(path):
    rows = list(csv(path))
    return rows[0], rows[1:]


def candidates(vals):
    u = sorted(set(vals))
    if len(u) > 20:
        pts = sorted({u[int(i * (len(u) - 1) / 19)] for i in range(20)})
    else:
        pts = u
    out = []
    for i, a in enumerate(pts):
        for b in pts[i:]:
            out.append((a, b))
    return out


def best_region(col_vals, target):
    n = len(col_vals)
    tot = sum(target)
    if tot == 0:
        return None
    numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in col_vals)
    best = None
    if numeric:
        cands = candidates(col_vals)
        for a, b in cands:
            inn = [t for v, t in zip(col_vals, target) if a <= v <= b]
            if len(inn) < max(3, n // 20) or len(inn) == n:
                continue
            hit = sum(inn)
            prec, cov = hit / len(inn), hit / tot
            s = prec * cov
            if best is None or s > best[0]:
                best = (s, a, b, prec, cov)
    else:
        for v in set(col_vals):
            inn = [t for x, t in zip(col_vals, target) if x == v]
            if len(inn) < 3 or len(inn) == n:
                continue
            hit = sum(inn)
            s = hit / len(inn) * hit / tot
            if best is None or s > best[0]:
                best = (s, v, v, hit / len(inn), hit / tot)
    return best


def main():
    path = sys.argv[1]
    names, data = load(path)
    tbl = Tbl([names] + data)
    ycol = tbl.cols.y[0].at
    rows = tbl.rows
    n = len(rows)
    if len(sys.argv) > 2:
        chosen = {int(a) for a in sys.argv[2:]}
        target = [1 if i in chosen else 0 for i in range(n)]
    else:
        ys = sorted(r[ycol] for r in rows)
        thr = ys[int(0.75 * (n - 1))]
        target = [1 if r[ycol] > thr else 0 for r in rows]
    base = sum(target) / n
    print("rows=%d expensive=%d (base rate %.2f)" % (n, sum(target), base))
    res = []
    for c in tbl.cols.x:
        vals = [r[c.at] for r in rows]
        b = best_region(vals, target)
        if b and b[3] > base * 1.2:
            res.append((b[0], c.name, b))
    res.sort(key=lambda t: -t[0])
    factors = []
    for s, name, b in res[:6]:
        _, a, hi, prec, cov = b
        print("%s in [%s, %s]: %.0f%% of rows there are expensive, covers %.0f%% of expensive"
              % (name, a, hi, 100 * prec, 100 * cov))
        if a == hi:
            factors.append({"column": name, "value": a})
        else:
            factors.append({"column": name, "lo": a, "hi": hi})
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
