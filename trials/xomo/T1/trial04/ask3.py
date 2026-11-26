import csv
import json
import math
import sys


def load(path, wanted=None):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = []
        for i, r in enumerate(rd):
            if not r:
                continue
            if wanted is not None and i not in wanted:
                continue
            rows.append((i, r))
    return header, rows


def num(x):
    try:
        return float(x)
    except (ValueError, TypeError):
        return None


def mann_whitney(a, b):
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return 1.0, 0.0
    allv = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    n = len(allv)
    ranks = [0.0] * n
    tie_term = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and allv[j + 1][0] == allv[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    r1 = sum(ranks[k] for k in range(n) if allv[k][1] == 0)
    u1 = r1 - n1 * (n1 + 1) / 2
    mu = n1 * n2 / 2
    var = n1 * n2 / 12 * ((n + 1) - tie_term / (n * (n - 1))) if n > 1 else 0
    delta = 2 * u1 / (n1 * n2) - 1
    if var <= 0:
        return 1.0, delta
    z = (u1 - mu) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    return p, delta


def verdict(a, b):
    p, d = mann_whitney(a, b)
    diff = p < 0.05 and abs(d) >= 0.147
    return ("DIFFERENT" if diff else "SAME"), p, d


def median(v):
    s = sorted(v)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def analyse(path, wanted=None):
    header, rows = load(path, wanted)
    ix = {h: k for k, h in enumerate(header)}
    out = {"named": "SAME", "coin": "SAME"}
    si, ri = ix.get("SCED"), ix.get("RISKS-")
    if si is None or ri is None:
        return out, ["Required columns missing."]
    data = []
    for i, r in rows:
        if len(r) <= max(si, ri):
            continue
        s, k = num(r[si]), num(r[ri])
        if s is None or k is None:
            continue
        data.append((s, k, r))
    med = median([d[0] for d in data])
    hi = [d[1] for d in data if d[0] > med]
    lo = [d[1] for d in data if d[0] <= med]
    v, p, d = verdict(hi, lo)
    out["named"] = v
    msgs = []
    msgs.append("Relaxed schedule (SCED > median %.3g): %d plans, median risk %.3f" % (med, len(hi), median(hi)))
    msgs.append("Other plans: %d plans, median risk %.3f" % (len(lo), median(lo)))
    msgs.append("Mann-Whitney p=%.4g, Cliff's delta=%.3f -> %s" % (p, d, v))
    if v == "DIFFERENT":
        direction = "less" if median(hi) < median(lo) else "more"
        msgs.append("The relaxed plans really carry %s risk." % direction)
    else:
        msgs.append("No real difference in risk: the folklore is not supported.")
    ci = ix.get("coin")
    if ci is not None:
        h, t = [], []
        for s, k, r in data:
            if len(r) > ci:
                c = r[ci].strip().lower()
                if c == "heads":
                    h.append(k)
                elif c == "tails":
                    t.append(k)
        v2, p2, d2 = verdict(h, t)
        out["coin"] = v2
        msgs.append("Check (coin heads vs tails): p=%.4g, delta=%.3f -> %s" % (p2, d2, v2))
    return out, msgs


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    wanted = None
    if len(sys.argv) > 2:
        try:
            wanted = set(int(x) for x in sys.argv[2:])
        except ValueError:
            wanted = None
    out, msgs = analyse(sys.argv[1], wanted)
    for m in msgs:
        print(m)
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
