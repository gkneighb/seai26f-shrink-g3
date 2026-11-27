import sys, json
from ezr import csv, Tbl


def analyze(path, given=None):
    tbl = Tbl(csv(path))
    rows = tbl.rows
    ys = [tbl.disty(r) for r in rows]
    if given:
        bad = set(i for i in given if 0 <= i < len(rows))
    else:
        order = sorted(range(len(rows)), key=lambda i: -ys[i])
        bad = set(order[:max(1, len(rows) // 4)])
    nb = len(bad)
    ng = max(1, len(rows) - nb)
    nb = max(1, nb)
    cands = []
    for c in tbl.cols.x:
        vals = [(r[c.at], i in bad) for i, r in enumerate(rows) if r[c.at] != "?"]
        if not vals:
            continue
        numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v, _ in vals)
        best = None

        def score(inb):
            b = sum(1 for _, k in inb if k) / nb
            g = sum(1 for _, k in inb if not k) / ng
            if b <= g:
                return 0
            return b * b / (b + g + 1e-32)
        if not numeric:
            for v in set(x for x, _ in vals):
                s = score([p for p in vals if p[0] == v])
                if best is None or s > best[0]:
                    best = (s, {"column": c.name, "value": v})
        else:
            d = sorted(set(x for x, _ in vals))
            if len(d) > 12:
                edges = sorted(set(d[int(j * (len(d) - 1) / 10)] for j in range(11)))
            else:
                edges = d
            for a in range(len(edges)):
                for z in range(a, len(edges)):
                    lo, hi = edges[a], edges[z]
                    s = score([p for p in vals if lo <= p[0] <= hi])
                    if lo == edges[0] and hi == edges[-1]:
                        continue
                    if best is None or s > best[0]:
                        if lo == hi and len(d) <= 12:
                            f = {"column": c.name, "value": lo}
                        else:
                            f = {"column": c.name, "lo": lo, "hi": hi}
                        best = (s, f)
        if best and best[0] > 0:
            cands.append(best)
    cands.sort(key=lambda t: -t[0])
    return [f for _, f in cands[:6]], cands, len(rows), len(bad)


def main():
    path = sys.argv[1]
    given = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    factors, cands, n, nbad = analyze(path, given)
    print("Rows: %d, treated as bad: %d" % (n, nbad))
    print("Bad plans most commonly share:")
    for s, f in cands[:6]:
        if "value" in f:
            print("  %s = %s (score %.3f)" % (f["column"], f["value"], s))
        else:
            print("  %s in %s..%s (score %.3f)" % (f["column"], f["lo"], f["hi"], s))
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
