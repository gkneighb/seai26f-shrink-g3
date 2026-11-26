import sys, csv, math, json


def load(path, only=None):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    if only is not None:
        keep = set(only)
        rows = [r for i, r in enumerate(rows) if i in keep]
    return header, rows


def num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def median(v):
    v = sorted(v)
    n = len(v)
    if n == 0:
        return float("nan")
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def mann_whitney(a, b):
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return 1.0, 0.0
    allv = sorted([(x, 0) for x in a] + [(x, 1) for x in b])
    N = len(allv)
    ranks = [0.0] * N
    tie_term = 0.0
    i = 0
    while i < N:
        j = i
        while j + 1 < N and allv[j + 1][0] == allv[i][0]:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = r
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    r1 = sum(ranks[k] for k in range(N) if allv[k][1] == 0)
    u1 = r1 - n1 * (n1 + 1) / 2
    mu = n1 * n2 / 2
    var = n1 * n2 / 12 * ((N + 1) - tie_term / (N * (N - 1))) if N > 1 else 0
    if var <= 0:
        return 1.0, 0.0
    z = (u1 - mu) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    delta = 2 * u1 / (n1 * n2) - 1
    return p, delta


def verdict(a, b):
    p, d = mann_whitney(a, b)
    diff = p < 0.05 and abs(d) >= 0.147
    return ("DIFFERENT" if diff else "SAME"), p, d


def main():
    path = sys.argv[1]
    only = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else None
    header, rows = load(path, only)
    idx = {h: i for i, h in enumerate(header)}
    ri = idx["RISKS-"]
    si = idx["SCED"]

    data = []
    for r in rows:
        if len(r) < len(header):
            continue
        s, k = num(r[si]), num(r[ri])
        if s is None or k is None:
            continue
        data.append((s, k, r))
    med = median([d[0] for d in data])
    hi = [d[1] for d in data if d[0] > med]
    lo = [d[1] for d in data if d[0] <= med]
    named, p, d = verdict(hi, lo)

    print("SCED median: %g" % med)
    print("Relaxed half (SCED > median): n=%d, median risk=%.3f, mean=%.3f"
          % (len(hi), median(hi), sum(hi) / max(1, len(hi))))
    print("Other rows: n=%d, median risk=%.3f, mean=%.3f"
          % (len(lo), median(lo), sum(lo) / max(1, len(lo))))
    print("Mann-Whitney p=%.4g, Cliff's delta=%.3f" % (p, d))
    if named == "DIFFERENT":
        if median(hi) < median(lo) or (median(hi) == median(lo) and d < 0):
            print("The relaxed plans really do carry less risk.")
        else:
            print("The groups differ, but relaxed plans do NOT carry less risk.")
    else:
        print("No reliable difference in risk: the folklore is not supported.")

    coin = "SAME"
    if "coin" in idx:
        ci = idx["coin"]
        h, t = [], []
        for r in rows:
            if len(r) < len(header):
                continue
            k = num(r[ri])
            if k is None:
                continue
            c = r[ci].strip().lower()
            if c == "heads":
                h.append(k)
            elif c == "tails":
                t.append(k)
        coin, cp, cd = verdict(h, t)
        print("Coin check: p=%.4g, delta=%.3f -> %s" % (cp, cd, coin))

    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
