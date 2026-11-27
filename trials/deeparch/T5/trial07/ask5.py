import sys, json
from ezr import csv


def load(path):
    rows = list(csv(path))
    return rows[0], rows[1:]


def best_range(vals, flags):
    """Best contiguous range of x values separating expensive rows (flags) from the rest."""
    pairs = [(v, f) for v, f in zip(vals, flags) if v != "?"]
    ne = sum(1 for _, f in pairs if f)
    nr = len(pairs) - ne
    if ne == 0 or nr == 0:
        return None
    ds = sorted(set(v for v, _ in pairs))
    numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in ds)
    if not numeric:
        best = None
        for d in ds:
            pe = sum(1 for v, f in pairs if v == d and f) / ne
            pr = sum(1 for v, f in pairs if v == d and not f) / nr
            if best is None or pe - pr > best[0]:
                best = (pe - pr, d, d)
        return best
    if len(ds) > 20:
        ds = [ds[int(i * (len(ds) - 1) / 19)] for i in range(20)]
        ds = sorted(set(ds))
    best = None
    for i in range(len(ds)):
        for j in range(i, len(ds)):
            lo, hi = ds[i], ds[j]
            pe = sum(1 for v, f in pairs if f and lo <= v <= hi) / ne
            pr = sum(1 for v, f in pairs if not f and lo <= v <= hi) / nr
            s = pe - pr
            if best is None or s > best[0] + 1e-12:
                best = (s, lo, hi)
    return best


def main():
    path = sys.argv[1]
    given = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    names, rows = load(path)
    gi = len(names) - 1
    xs = [i for i, n in enumerate(names)
          if i != gi and not n.endswith("X") and not n.endswith(("+", "-"))]
    ys = [r[gi] for r in rows]
    if given:
        gs = set(given)
        flags = [i in gs for i in range(len(rows))]
    else:
        srt = sorted(ys)
        cut = srt[int(len(srt) * 0.75)]
        flags = [y >= cut and y != "?" for y in ys]
    n_exp = sum(flags)
    print("rows: %d, expensive rows: %d (%s)" % (
        len(rows), n_exp,
        "given rows" if given else "top 25%% of %s" % names[gi]))
    res = []
    for i in xs:
        vals = [r[i] for r in rows]
        b = best_range(vals, flags)
        if b:
            res.append((b[0], names[i], b[1], b[2]))
    res.sort(key=lambda t: -t[0])
    factors = []
    for s, n, lo, hi in res[:6]:
        if s <= 0:
            continue
        if lo == hi:
            print("%s == %s  (separation %.2f)" % (n, lo, s))
            factors.append({"column": n, "value": lo})
        else:
            print("%s in %s..%s  (separation %.2f)" % (n, lo, hi, s))
            factors.append({"column": n, "lo": lo, "hi": hi})
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
