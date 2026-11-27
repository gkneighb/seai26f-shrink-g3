import sys
import json
import math

from ask1 import load


def num(r, i):
    if i >= len(r):
        return None
    x = r[i].strip()
    if x == "" or x == "?":
        return None
    try:
        return float(x)
    except ValueError:
        return None


def compare(a, b):
    """Mann-Whitney U (tie-corrected normal approx) plus Cliff's delta."""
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
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    r1 = sum(ranks[k] for k in range(n) if allv[k][1] == 0)
    u1 = r1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    var = n1 * n2 / 12.0 * ((n + 1) - tie_term / (n * (n - 1))) if n > 1 else 0.0
    if var <= 0:
        return 1.0, 0.0
    z = (u1 - mu) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    delta = 2.0 * u1 / (n1 * n2) - 1.0
    return p, delta


def verdict(p, delta):
    return "DIFFERENT" if (p < 0.05 and abs(delta) >= 0.147) else "SAME"


def split_test(groups_a, groups_b):
    p, d = compare(groups_a, groups_b)
    return p, d, verdict(p, d)


def analyse(header, rows):
    ri = header.index("RISKS-")
    si = header.index("SCED")
    sced = [(num(r, si), num(r, ri)) for r in rows]
    vals = sorted(s for s, _ in sced if s is not None)
    out = {}
    info = {}
    if vals:
        m = len(vals)
        med = vals[m // 2] if m % 2 else (vals[m // 2 - 1] + vals[m // 2]) / 2.0
        hi = [r for s, r in sced if s is not None and r is not None and s > med]
        lo = [r for s, r in sced if s is not None and r is not None and s <= med]
        info["named"] = (med, hi, lo)
        out["named"] = split_test(hi, lo)
    else:
        out["named"] = (1.0, 0.0, "SAME")
    if "coin" in header:
        ci = header.index("coin")
        h, t = [], []
        for r in rows:
            rk = num(r, ri)
            if rk is None or ci >= len(r):
                continue
            c = r[ci].strip().lower()
            if c == "heads":
                h.append(rk)
            elif c == "tails":
                t.append(rk)
        out["coin"] = split_test(h, t)
        info["coin"] = (h, t)
    else:
        out["coin"] = (1.0, 0.0, "SAME")
    return out, info


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    out, info = analyse(header, rows)
    if "named" in info:
        med, hi, lo = info["named"]
        print(f"SCED median = {med}. Relaxed half (SCED > median): n={len(hi)}, "
              f"mean RISKS-={mean(hi):.3f}; other rows: n={len(lo)}, "
              f"mean RISKS-={mean(lo):.3f}")
    p, d, v = out["named"]
    print(f"Relaxed vs rest on RISKS-: Mann-Whitney p={p:.4g}, Cliff's delta={d:.3f} -> {v}")
    if "coin" in info:
        h, t = info["coin"]
        print(f"Check, coin heads (n={len(h)}, mean {mean(h):.3f}) vs tails "
              f"(n={len(t)}, mean {mean(t):.3f})")
    p, d, v = out["coin"]
    print(f"Coin check: p={p:.4g}, Cliff's delta={d:.3f} -> {v}")
    if out["named"][2] == "DIFFERENT":
        print("The relaxed-schedule plans differ in risk from the others "
              "(see the means above for direction).")
    else:
        print("No real difference in risk: the gap is within noise.")
    print("RESULT " + json.dumps({"named": out["named"][2], "coin": out["coin"][2]}))


if __name__ == "__main__":
    main()
