import sys, json
from ezr import Tbl, csv, Num


def load(file, picks):
    tbl = Tbl(csv(file))
    idx = list(range(len(tbl.rows)))
    if picks:
        idx = [i for i in picks if 0 <= i < len(tbl.rows)]
    return tbl, idx


def best_range(vals, bad, totbad):
    # vals: list of (x, isbad) with known x
    xs = sorted(set(v for v, _ in vals))
    if len(xs) > 12:
        xs = [xs[int(k * (len(xs) - 1) / 11)] for k in range(12)]
        xs = sorted(set(xs))
    best = None
    for a in range(len(xs)):
        for b in range(a, len(xs)):
            lo, hi = xs[a], xs[b]
            n = nb = 0
            for v, isb in vals:
                if lo <= v <= hi:
                    n += 1
                    nb += isb
            if n == 0 or nb == 0:
                continue
            prec = nb / n
            rec = nb / totbad
            s = prec * rec
            if best is None or s > best[0]:
                best = (s, lo, hi, prec, rec)
    return best


def best_value(vals, totbad):
    d = {}
    for v, isb in vals:
        n, nb = d.get(v, (0, 0))
        d[v] = (n + 1, nb + isb)
    best = None
    for v, (n, nb) in d.items():
        if nb == 0:
            continue
        prec, rec = nb / n, nb / totbad
        s = prec * rec
        if best is None or s > best[0]:
            best = (s, v, v, prec, rec)
    return best


def main(file, picks):
    tbl, idx = load(file, picks)
    rows = [tbl.rows[i] for i in idx]
    if not rows:
        print("no rows")
        print("RESULT " + json.dumps({"factors": []}))
        return
    ds = sorted(tbl.disty(r) for r in rows)
    cut = ds[int(len(ds) * 0.75)]
    isbad = {id(r): 1 if tbl.disty(r) > cut else 0 for r in rows}
    totbad = sum(isbad.values()) or 1
    base = totbad / len(rows)
    print("rows analysed: %d, bad (worst quarter by distance to heaven): %d"
          % (len(rows), totbad))
    found = []
    for c in tbl.cols.x:
        vals = [(r[c.at], isbad[id(r)]) for r in rows if r[c.at] != "?"]
        if not vals:
            continue
        if isinstance(c, Num):
            b = best_range(vals, isbad, totbad)
        else:
            b = best_value(vals, totbad)
        if b and b[3] > base:
            found.append((b[0], c.name, b))
    found.sort(key=lambda t: -t[0])
    out = []
    print("Factors most common among bad plans (precision = share of plans "
          "with this setting that are bad; base rate %.2f):" % base)
    for s, name, b in found[:6]:
        _, lo, hi, prec, rec = b
        if lo == hi:
            out.append({"column": name, "value": lo})
            print("  %s = %s  precision %.2f recall %.2f" % (name, lo, prec, rec))
        else:
            out.append({"column": name, "lo": lo, "hi": hi})
            print("  %s in %s..%s  precision %.2f recall %.2f"
                  % (name, lo, hi, prec, rec))
    print("RESULT " + json.dumps({"factors": out}))


if __name__ == "__main__":
    picks = [int(a) for a in sys.argv[2:]]
    main(sys.argv[1], picks)
