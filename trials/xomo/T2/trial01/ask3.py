import sys
import json
import math

from ask1 import load, to_num


def ranks(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    r = [0.0] * len(vals)
    i = 0
    tie_term = 0.0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    return r, tie_term


def compare(a, b):
    """Mann-Whitney U test (normal approx) plus Cliff's delta."""
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return 1.0, 0.0
    r, tie = ranks(a + b)
    u1 = sum(r[:n1]) - n1 * (n1 + 1) / 2
    n = n1 + n2
    mu = n1 * n2 / 2
    var = n1 * n2 / 12 * ((n + 1) - tie / (n * (n - 1)))
    if var <= 0:
        return 1.0, 0.0
    z = (u1 - mu) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    delta = (2 * u1 / (n1 * n2)) - 1
    return p, delta


def verdict(a, b):
    p, d = compare(a, b)
    diff = p < 0.05 and abs(d) >= 0.147
    return ("DIFFERENT" if diff else "SAME"), p, d


def median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def mean(v):
    return sum(v) / len(v) if v else float("nan")


def analyse(header, data):
    ri = header.index("RISKS-")
    out = {}
    if "SCED" in header:
        si = header.index("SCED")
        pairs = []
        for r in data:
            s = to_num(r[si]) if si < len(r) else None
            k = to_num(r[ri]) if ri < len(r) else None
            if s is not None and k is not None:
                pairs.append((s, k))
        med = median([s for s, _ in pairs])
        hi = [k for s, k in pairs if s > med]
        lo = [k for s, k in pairs if s <= med]
        v, p, d = verdict(hi, lo)
        out["named"] = v
        print(f"SCED median={med}. Relaxed (SCED above median): n={len(hi)}, "
              f"mean RISKS={mean(hi):.3f}, median={median(hi) if hi else float('nan'):.3f}")
        print(f"Others: n={len(lo)}, mean RISKS={mean(lo):.3f}, "
              f"median={median(lo) if lo else float('nan'):.3f}")
        print(f"Mann-Whitney p={p:.4g}, Cliff's delta={d:.3f} -> {v}")
        if v == "DIFFERENT":
            print("Relaxed plans carry " + ("less" if mean(hi) < mean(lo) else "more") + " risk.")
        else:
            print("No real difference in risk: the gap is noise.")
    else:
        out["named"] = "SAME"
    if "coin" in header:
        ci = header.index("coin")
        h, t = [], []
        for r in data:
            k = to_num(r[ri]) if ri < len(r) else None
            if k is None or ci >= len(r):
                continue
            c = r[ci].strip().lower()
            if c == "heads":
                h.append(k)
            elif c == "tails":
                t.append(k)
        v, p, d = verdict(h, t)
        out["coin"] = v
        print(f"Check coin heads (n={len(h)}, mean={mean(h):.3f}) vs tails "
              f"(n={len(t)}, mean={mean(t):.3f}): p={p:.4g}, delta={d:.3f} -> {v}")
    else:
        out["coin"] = "SAME"
    return out


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, data = load(sys.argv[1])
    out = analyse(header, data)
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
