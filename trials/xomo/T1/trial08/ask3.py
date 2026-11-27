import sys, csv, math, json


def load(path, rows=None):
    with open(path, newline="") as f:
        r = list(csv.reader(f))
    header = [h.strip() for h in r[0]]
    data = [x for x in r[1:] if x]
    if rows:
        data = [data[i] for i in rows if 0 <= i < len(data)]
    return header, data


def num(s):
    try:
        return float(s)
    except Exception:
        return None


def mannwhitney(a, b):
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return 1.0, 0.0
    allv = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    ranks = [0.0] * len(allv)
    i = 0
    tie = 0.0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        t = j - i + 1
        tie += t ** 3 - t
        i = j + 1
    r1 = sum(rk for rk, (v, g) in zip(ranks, allv) if g == 0)
    u1 = r1 - n1 * (n1 + 1) / 2
    n = n1 + n2
    mu = n1 * n2 / 2
    var = n1 * n2 / 12 * ((n + 1) - tie / (n * (n - 1)))
    if var <= 0:
        return 1.0, 0.0
    z = (u1 - mu) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    delta = 2 * u1 / (n1 * n2) - 1
    return p, delta


def judge(a, b):
    p, d = mannwhitney(a, b)
    med = lambda x: sorted(x)[len(x) // 2] if x else float("nan")
    verdict = "DIFFERENT" if (p < 0.05 and abs(d) >= 0.147) else "SAME"
    return verdict, p, d, med(a), med(b)


def main():
    path = sys.argv[1]
    rows = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, data = load(path, rows)
    idx = {h: i for i, h in enumerate(header)}
    ri = idx["RISKS-"]
    si = idx["SCED"]
    sv = [num(x[si]) for x in data if len(x) > si and num(x[si]) is not None]
    s = sorted(sv)
    n = len(s)
    med = s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
    hi, lo = [], []
    for x in data:
        if len(x) <= max(ri, si):
            continue
        sc, rk = num(x[si]), num(x[ri])
        if sc is None or rk is None:
            continue
        (hi if sc > med else lo).append(rk)
    named, p, d, m1, m2 = judge(hi, lo)
    print("SCED median = %g; relaxed (above median) n=%d, others n=%d" % (med, len(hi), len(lo)))
    print("Median RISKS-: relaxed %g vs others %g (p=%.4g, Cliff's delta=%.3f)" % (m1, m2, p, d))
    if named == "DIFFERENT":
        print("Relaxed-schedule plans really differ in risk" +
              (" (lower)." if m1 < m2 else " (not lower)."))
    else:
        print("No real difference in risk; the claim looks like folklore.")
    coin = "SAME"
    if "coin" in idx:
        ci = idx["coin"]
        h, t = [], []
        for x in data:
            if len(x) <= max(ri, ci):
                continue
            rk = num(x[ri])
            if rk is None:
                continue
            c = x[ci].strip().lower()
            if c == "heads":
                h.append(rk)
            elif c == "tails":
                t.append(rk)
        coin, p2, d2, _, _ = judge(h, t)
        print("Check coin heads vs tails: p=%.4g, delta=%.3f -> %s" % (p2, d2, coin))
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
