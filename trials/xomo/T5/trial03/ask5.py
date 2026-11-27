import sys
from ezr import csv, Num, minkowski, the


def load(path):
    rows = list(csv(path))
    return rows[0], rows[1:]


def disty_all(names, rows):
    ys = [i for i, n in enumerate(names) if n.endswith(("+", "-"))]
    cols = {}
    for i in ys:
        c = Num(names[i], i)
        for r in rows:
            if isinstance(r[i], (int, float)):
                c.add(r[i])
        cols[i] = c
    out = []
    for r in rows:
        gs = [cols[i] for i in ys if isinstance(r[i], (int, float))]
        out.append(minkowski(gs, lambda c: abs(c.norm(r[c.at]) - c.heaven)) if gs else 0)
    return out


def candidates(vals):
    nums = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if len(nums) == len(vals):
        d = sorted(set(nums))
        if len(d) > 20:
            d = sorted(set(d[int(k * (len(d) - 1) / 10)] for k in range(11)))
        for a in range(len(d)):
            for b in range(a, len(d)):
                yield d[a], d[b], True
    else:
        for v in set(vals):
            yield v, v, False


def analyze(path, pick=None):
    names, rows = load(path)
    if pick:
        rows = [rows[i] for i in pick if 0 <= i < len(rows)]
    ds = disty_all(names, rows)
    order = sorted(range(len(rows)), key=lambda i: -ds[i])
    nb = max(1, len(rows) // 4)
    bad = set(order[:nb])
    n = len(rows)
    base = nb / n
    found = []
    for at, name in enumerate(names):
        if name.endswith(("+", "-", "X")) or name == "DATA":
            continue
        vals = [r[at] for r in rows]
        if any(v == "?" for v in vals):
            vals = [v for v in vals]
        best = None
        for lo, hi, isnum in candidates([v for v in vals if v != "?"]):
            inn = bi = 0
            for i, v in enumerate(vals):
                if v == "?":
                    continue
                ok = (lo <= v <= hi) if isnum else v == lo
                if ok:
                    inn += 1
                    bi += i in bad
            if inn < max(3, n * 0.05) or inn > n * 0.8:
                continue
            prec = bi / inn
            sc = prec * (bi / nb)
            if prec > base * 1.2 and (best is None or sc > best[0]):
                best = (sc, prec, lo, hi, isnum, inn)
        if best:
            found.append((best, name))
    found.sort(key=lambda t: -t[0][0])
    print("rows: %d, bad (worst quarter by distance to heaven): %d" % (n, nb))
    factors = []
    for (sc, prec, lo, hi, isnum, inn), name in found[:6]:
        if lo == hi:
            factors.append({"column": name, "value": lo})
            print("%s = %s: %.0f%% bad (base %.0f%%), %d rows" % (name, lo, prec * 100, base * 100, inn))
        else:
            factors.append({"column": name, "lo": lo, "hi": hi})
            print("%s in %s..%s: %.0f%% bad (base %.0f%%), %d rows" % (name, lo, hi, prec * 100, base * 100, inn))
    return factors


def main():
    import json
    pick = [int(a) for a in sys.argv[2:]] or None
    f = analyze(sys.argv[1], pick)
    print("RESULT " + json.dumps({"factors": f}))


if __name__ == "__main__":
    main()
