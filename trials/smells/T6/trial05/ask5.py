import sys, json
from ezr import Tbl, csv, Num


def labels(t, ids):
    # smelly = any known goal equals 1; skip rows whose goals are all unknown
    out = []
    for i in ids:
        r = t.rows[i]
        g = [r[y.at] for y in t.cols.y]
        g = [v for v in g if v != "?" and isinstance(v, (int, float))]
        if g:
            out.append((r, max(g) >= 1))
    return out


def f1(inr, smelly_in, total_smelly):
    if inr == 0 or smelly_in == 0 or total_smelly == 0:
        return 0
    p = smelly_in / inr
    rc = smelly_in / total_smelly
    return 2 * p * rc / (p + rc)


def best_for_col(c, data, base, tots):
    xy = [(r[c.at], s) for r, s in data if r[c.at] != "?"]
    if len(xy) < 4:
        return None
    best = None

    def offer(score, prec, n, fac):
        nonlocal best
        if prec > base and (best is None or score > best[0]):
            best = (score, prec, n, fac)

    vals = [x for x, _ in xy]
    numeric = isinstance(c, Num) and not any(isinstance(v, bool) for v in vals) \
        and all(isinstance(v, (int, float)) for v in vals)
    if not numeric:
        d = {}
        for x, s in xy:
            a = d.setdefault(x, [0, 0])
            a[0] += 1
            a[1] += s
        for v, (n, k) in d.items():
            offer(f1(n, k, tots), k / n, n, {"column": c.name, "value": v})
    else:
        xs = sorted(set(vals))
        if len(xs) > 24:
            cand = sorted({xs[int(q * (len(xs) - 1) / 24)] for q in range(25)})
        else:
            cand = xs
        lo_all, hi_all = xs[0], xs[-1]
        for th in cand:
            ins = [s for x, s in xy if x <= th]
            if ins:
                offer(f1(len(ins), sum(ins), tots), sum(ins) / len(ins), len(ins),
                      {"column": c.name, "lo": lo_all, "hi": th})
            nxt = [x for x in xs if x > th]
            ins = [s for x, s in xy if x >= th]
            if ins:
                offer(f1(len(ins), sum(ins), tots), sum(ins) / len(ins), len(ins),
                      {"column": c.name, "lo": th, "hi": hi_all})
    return best


def main(path, only=None):
    t = Tbl(csv(path))
    ids = list(range(len(t.rows)))
    if only:
        ids = [i for i in only if 0 <= i < len(t.rows)]
    data = labels(t, ids)
    tots = sum(s for _, s in data)
    base = tots / len(data) if data else 0
    print("%d labelled methods, %d smelly (base rate %.3f)" % (len(data), tots, base))
    found = []
    if data and tots:
        for c in t.cols.x:
            b = best_for_col(c, data, base, tots)
            if b:
                found.append(b)
    found.sort(key=lambda b: -b[0])
    top = found[:6]
    print("Metrics that most separate smelly methods (smell rate in range vs base):")
    for score, prec, n, fac in top:
        rng = fac["value"] if "value" in fac else "%s..%s" % (fac["lo"], fac["hi"])
        print("  %s in %s: %d methods, %.1f%% smelly, score %.3f"
              % (fac["column"], rng, n, 100 * prec, score))
    print("RESULT " + json.dumps({"factors": [b[3] for b in top]}))


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0], [int(a) for a in args[1:]] or None)
