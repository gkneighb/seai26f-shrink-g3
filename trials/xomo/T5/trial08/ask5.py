import sys, json
from ezr import csv, Tbl, Num


def load(file, picks):
    rows = list(csv(file))
    head, data = rows[0], rows[1:]
    if picks:
        data = [data[i] for i in picks if 0 <= i < len(data)]
    clean = []
    for r in data:
        r = list(r)
        for j, h in enumerate(head):
            if h[:1].isupper() and r[j] != "?" and (
                    isinstance(r[j], bool) or not isinstance(r[j], (int, float))):
                r[j] = "?"
        clean.append(r)
    return head, data, clean


def candidates(vals):
    d = sorted(set(vals))
    if len(d) > 12:
        s = sorted(vals)
        d = sorted(set(s[int(len(s) * k / 10)] for k in range(10)) | {s[-1]})
    return d


def analyse(file, picks):
    head, data, clean = load(file, picks)
    if not data:
        return []
    tbl = Tbl([head] + clean)
    ds = [tbl.disty(r) for r in tbl.rows]
    order = sorted(range(len(ds)), key=lambda i: -ds[i])
    nbad = max(1, len(ds) // 3)
    bad = set(order[:nbad])
    N = len(ds)
    base = nbad / N
    found = []
    for c in tbl.cols.x:
        j = c.at
        idx = [i for i in range(N) if data[i][j] != "?"]
        if len(idx) < 2:
            continue
        vals = [data[i][j] for i in idx]
        best = None
        if isinstance(c, Num) and all(isinstance(v, (int, float)) for v in vals):
            cs = candidates(vals)
            for a in range(len(cs)):
                for b in range(a, len(cs)):
                    lo, hi = cs[a], cs[b]
                    if a == 0 and b == len(cs) - 1:
                        continue
                    ins = [i for i in idx if lo <= data[i][j] <= hi]
                    best = consider(best, ins, bad, base, N,
                                    {"column": c.name, "lo": lo, "hi": hi})
        else:
            for v in set(vals):
                ins = [i for i in idx if data[i][j] == v]
                best = consider(best, ins, bad, base, N,
                                {"column": c.name, "value": v})
        if best and best[0] > 0:
            found.append(best)
    found.sort(key=lambda t: -t[0])
    return [(f, s, p) for s, f, p in found[:6]]


def consider(best, ins, bad, base, N, fac):
    if len(ins) < max(3, 0.08 * N):
        return best
    p = sum(1 for i in ins if i in bad) / len(ins)
    s = (p - base) * (len(ins) / N) ** 0.5
    if best is None or s > best[0]:
        return (s, fac, p)
    return best


def main():
    file = sys.argv[1]
    picks = [int(x) for x in sys.argv[2:]]
    res = analyse(file, picks)
    print("Worst third of plans (by distance to heaven on effort, months, defects, risks)")
    print("are most distinguished by:")
    for f, s, p in res:
        if "value" in f:
            d = "%s = %s" % (f["column"], f["value"])
        else:
            d = "%s in %s..%s" % (f["column"], f["lo"], f["hi"])
        print("  %-28s %.0f%% of matching rows are bad" % (d, 100 * p))
    print("RESULT " + json.dumps({"factors": [f for f, _, _ in res]}))


if __name__ == "__main__":
    main()
