import csv, sys, json, math


def load(path, only=None):
    with open(path, newline="") as f:
        r = list(csv.reader(f))
    header = [h.strip() for h in r[0]]
    rows = r[1:]
    idx = list(range(len(rows)))
    if only:
        idx = [i for i in only if 0 <= i < len(rows)]
    return header, [(i, rows[i]) for i in idx]


def conv(v, numeric):
    v = v.strip()
    if v == "?" or v == "":
        return None
    if numeric:
        try:
            return float(v)
        except ValueError:
            return None
    return v


def analyse(header, data):
    cols = []
    goals = []
    for j, h in enumerate(header):
        if h.endswith("X"):
            continue
        num = h[0].isupper()
        if h.endswith("+") or h.endswith("-"):
            goals.append((j, h, h.endswith("+")))
        else:
            cols.append((j, h, num))
    recs = []
    for i, row in data:
        if len(row) < len(header):
            continue
        g = []
        ok = True
        for j, h, mx in goals:
            v = conv(row[j], True)
            if v is None:
                ok = False
                break
            g.append(v)
        if ok:
            recs.append((i, row, g))
    if not recs or not goals:
        return [], 0, 0
    nG = len(goals)
    lo = [min(r[2][k] for r in recs) for k in range(nG)]
    hi = [max(r[2][k] for r in recs) for k in range(nG)]
    scores = []
    for i, row, g in recs:
        s = 0
        for k in range(nG):
            d = (g[k] - lo[k]) / (hi[k] - lo[k]) if hi[k] > lo[k] else 0
            if goals[k][2]:
                d = 1 - d
            s += d
        scores.append(s / nG)
    order = sorted(scores)
    cut = order[int(len(order) * 0.75)]
    bad = [s > cut or (s == cut and cut > order[0] and False) for s in scores]
    if sum(bad) == 0:
        bad = [s >= cut for s in scores]
    nb = sum(bad)
    N = len(recs)
    base = nb / N
    found = []
    for j, h, num in cols:
        vals = [conv(r[1][j], num) for r in recs]
        best = None

        def evalf(pred, desc):
            nonlocal best
            cov = [k for k in range(N) if vals[k] is not None and pred(vals[k])]
            if not cov:
                return
            hit = sum(1 for k in cov if bad[k])
            prec = hit / len(cov)
            lift = prec - base
            if lift <= 0:
                return
            sc = lift * math.sqrt(len(cov) / N) * (hit / nb)**0.5
            if best is None or sc > best[0]:
                best = (sc, desc, prec, len(cov))

        if num:
            u = sorted(set(v for v in vals if v is not None))
            if len(u) > 12:
                u = [u[int(t * (len(u) - 1) / 9)] for t in range(10)]
                u = sorted(set(u))
            for a in range(len(u)):
                for b in range(a, len(u)):
                    la, hb = u[a], u[b]
                    if a == 0 and b == len(u) - 1:
                        continue
                    evalf(lambda x, la=la, hb=hb: la <= x <= hb,
                          {"column": h, "lo": la, "hi": hb})
        else:
            for v in set(x for x in vals if x is not None):
                evalf(lambda x, v=v: x == v, {"column": h, "value": v})
        if best:
            found.append(best)
    found.sort(key=lambda t: -t[0])
    return found[:6], nb, N


def main():
    path = sys.argv[1]
    only = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    header, data = load(path, only or None)
    found, nb, N = analyse(header, data)
    print("Bad plans = worst 25%% on combined normalised EFFORT, MONTHS, DEFECTS, RISKS (%d of %d)." % (nb, N))
    print("Factors most common among bad plans:")
    for sc, d, prec, n in found:
        if "value" in d:
            t = "%s = %s" % (d["column"], d["value"])
        else:
            t = "%s in [%g, %g]" % (d["column"], d["lo"], d["hi"])
        print("  %s  (%d rows, %.0f%% of them bad)" % (t, n, prec * 100))
    print("RESULT " + json.dumps({"factors": [f[1] for f in found]}))


if __name__ == "__main__":
    main()
