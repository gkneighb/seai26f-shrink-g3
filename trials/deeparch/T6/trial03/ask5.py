import sys, json
from ezr import Tbl, csv
from ask2 import isnum


def load(file):
    return Tbl(csv(file))


def mean(v):
    return sum(v) / len(v) if v else 0.0


def sd(v):
    if len(v) < 2:
        return 0.0
    m = mean(v)
    return (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5


def score(ins, outs, s):
    # standardised mean gap: how much dearer the group is than the rest
    return (mean(ins) - mean(outs)) / (s + 1e-32)


def candidates(vals):
    """Yield (descriptor, predicate) for a column's values."""
    d = sorted(set(vals))
    if len(d) <= 8 or not all(isnum(v) for v in d):
        for v in d:
            yield {"value": v}, (lambda x, v=v: x == v)
        if not all(isnum(v) for v in d):
            return
    nb = min(8, len(d))
    edges = [d[min(len(d) - 1, (k * len(d)) // nb)] for k in range(nb)]
    edges = sorted(set(edges))
    bins = []
    for k, lo in enumerate(edges):
        hi_excl = edges[k + 1] if k + 1 < len(edges) else None
        members = [v for v in d if v >= lo and (hi_excl is None or v < hi_excl)]
        if members:
            bins.append((members[0], members[-1]))
    for i in range(len(bins)):
        for j in range(i, len(bins)):
            lo, hi = bins[i][0], bins[j][1]
            if lo == d[0] and hi == d[-1]:
                continue
            yield {"lo": lo, "hi": hi}, (lambda x, lo=lo, hi=hi: lo <= x <= hi)


def explain(t, rows):
    y = t.cols.y[0]
    rows = [r for r in rows if isnum(r[y.at])]
    bills = [r[y.at] for r in rows]
    if len(rows) < 6:
        return [], bills
    s = sd(bills)
    minn = max(3, int(0.05 * len(rows)))
    best = []
    for c in t.cols.x:
        pairs = [(r[c.at], r[y.at]) for r in rows if r[c.at] != "?"]
        if not pairs:
            continue
        top = None
        for desc, pred in candidates([p[0] for p in pairs]):
            ins = [b for x, b in pairs if pred(x)]
            outs = [b for x, b in pairs if not pred(x)]
            if len(ins) < minn or len(outs) < minn:
                continue
            sc = score(ins, outs, s)
            # slight preference for narrower, broader-support descriptions
            if sc > 0 and (top is None or sc > top[0] + 1e-9):
                top = (sc, desc, len(ins), mean(ins), mean(outs))
        if top:
            best.append((top[0], c.name, top[1], top[2], top[3], top[4]))
    best.sort(key=lambda p: -p[0])
    return best[:6], bills


def main(argv):
    t = load(argv[0])
    rows = t.rows
    if len(argv) > 1:
        idx = {int(a) for a in argv[1:] if a.lstrip("-").isdigit()}
        rows = [r for i, r in enumerate(t.rows) if i in idx]
    y = t.cols.y[0]
    best, bills = explain(t, rows)
    factors = []
    if bills:
        print("Runs: %d, mean %s %.4g, median %.4g, max %.4g"
              % (len(bills), y.name, mean(bills),
                 sorted(bills)[len(bills) // 2], max(bills)))
    print("Knob settings linked to expensive runs (most important first):")
    for sc, name, desc, n, mi, mo in best:
        if "value" in desc:
            txt = "%s = %s" % (name, desc["value"])
        else:
            txt = "%s in [%s, %s]" % (name, desc["lo"], desc["hi"])
        print("  %s: n=%d, mean bill %.4g vs %.4g elsewhere (effect %.2f sd)"
              % (txt, n, mi, mo, sc))
        f = {"column": name}
        f.update(desc)
        factors.append(f)
    if not factors:
        print("No clear knob explains the expensive runs.")
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main(sys.argv[1:])
