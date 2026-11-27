import sys, json
from ezr import Tbl, csv


def tonum(v):
    if isinstance(v, bool):
        return 1 if v else 0
    if isinstance(v, (int, float)):
        return v
    return None


def smelly(r, ys):
    vals = [tonum(r[c.at]) for c in ys]
    if any(v is None for v in vals):
        return None
    return 1 if any(v > 0.5 for v in vals) else 0


def f1(inside, total_pos):
    n, p = inside
    if n == 0 or p == 0:
        return 0.0
    prec, rec = p / n, p / total_pos
    return 2 * prec * rec / (prec + rec)


def best_for_numeric(pairs, base, totpos):
    vals = sorted(set(x for x, _ in pairs))
    if len(vals) < 2:
        return None
    if len(vals) > 12:
        cuts = sorted(set(vals[int(i * (len(vals) - 1) / 11)] for i in range(12)))
    else:
        cuts = vals
    if vals[0] not in cuts:
        cuts = [vals[0]] + cuts
    if vals[-1] not in cuts:
        cuts = cuts + [vals[-1]]
    best = None
    n = len(pairs)
    for i, a in enumerate(cuts):
        for b in cuts[i:]:
            if a == vals[0] and b == vals[-1]:
                continue
            ins = [y for x, y in pairs if a <= x <= b]
            if len(ins) < max(3, 0.02 * n):
                continue
            prec = sum(ins) / len(ins)
            if prec <= base:
                continue
            s = f1((len(ins), sum(ins)), totpos)
            if best is None or s > best[0]:
                best = (s, a, b, prec, len(ins))
    return best


def analyse(t):
    ys = t.cols.y
    data = []
    for r in t.rows:
        s = smelly(r, ys)
        if s is not None:
            data.append((r, s))
    if not data:
        return [], 0, 0
    totpos = sum(s for _, s in data)
    base = totpos / len(data)
    found = []
    if totpos == 0:
        return found, base, len(data)
    for c in t.cols.x:
        pairs = []
        for r, s in data:
            v = r[c.at]
            if v == "?":
                continue
            if c.__class__.__name__ == "Sym":
                pairs.append((v, s))
            else:
                x = tonum(v)
                if x is not None:
                    pairs.append((x, s))
        if not pairs:
            continue
        if c.__class__.__name__ == "Sym":
            best = None
            for k in set(x for x, _ in pairs):
                ins = [y for x, y in pairs if x == k]
                if len(ins) < 3:
                    continue
                prec = sum(ins) / len(ins)
                if prec <= base:
                    continue
                sc = f1((len(ins), sum(ins)), totpos)
                if best is None or sc > best[0]:
                    best = (sc, k, prec, len(ins))
            if best:
                found.append((best[0], {"column": c.name, "value": best[1]},
                              best[2], best[3]))
        else:
            b = best_for_numeric(pairs, base, totpos)
            if b:
                sc, a, hi, prec, n = b
                found.append((sc, {"column": c.name, "lo": a, "hi": hi}, prec, n))
    found.sort(key=lambda f: -f[0])
    return found, base, len(data)


def main():
    t = Tbl(csv(sys.argv[1]))
    found, base, n = analyse(t)
    top = found[:6]
    print("Labelled methods: %d; base smell rate (either smell): %.3f" % (n, base))
    print("Metric ranges most associated with smelly methods:")
    for sc, f, prec, cnt in top:
        print(" %s  -> smell rate %.3f over %d methods (score %.3f)" %
              (json.dumps({k: v for k, v in f.items() if k != "column"}),
               prec, cnt, sc) if False else
              " %s: %s -> smell rate %.3f over %d methods (score %.3f)" %
              (f["column"], {k: v for k, v in f.items() if k != "column"},
               prec, cnt, sc))
    print("RESULT " + json.dumps({"factors": [f for _, f, _, _ in top]}))


if __name__ == "__main__":
    main()
