import json
import math
import sys

from ask1 import load, to_float


def ranks(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    rk = [0.0] * len(vals)
    ties = []
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            rk[order[k]] = avg
        ties.append(j - i + 1)
        i = j + 1
    return rk, ties


def compare(a, b):
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return 1.0, 0.0
    rk, ties = ranks(a + b)
    r1 = sum(rk[:n1])
    u = r1 - n1 * (n1 + 1) / 2.0
    n = n1 + n2
    mu = n1 * n2 / 2.0
    tie_term = sum(t ** 3 - t for t in ties)
    var = n1 * n2 / 12.0 * ((n + 1) - tie_term / (n * (n - 1))) if n > 1 else 0
    delta = 2 * u / (n1 * n2) - 1
    if var <= 0:
        return 1.0, delta
    z = (u - mu) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    return p, delta


def verdict(a, b):
    p, d = compare(a, b)
    return ("DIFFERENT" if (p < 0.05 and abs(d) >= 0.147) else "SAME"), p, d


def median(v):
    s = sorted(v)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        print('RESULT {"named": "SAME", "coin": "SAME"}')
        return
    header, rows = load(sys.argv[1])
    ri = header.index("RISKS-") if "RISKS-" in header else None
    si = header.index("SCED") if "SCED" in header else None
    ci = header.index("coin") if "coin" in header else None

    def get(r, i):
        return rows[r][i].strip() if i is not None and i < len(rows[r]) else "?"

    named, coin = "SAME", "SAME"
    if ri is not None and si is not None:
        sv = [to_float(get(r, si)) for r in range(len(rows))]
        med = median([v for v in sv if v is not None])
        hi, lo = [], []
        for r in range(len(rows)):
            risk = to_float(get(r, ri))
            if risk is None:
                continue
            if sv[r] is not None and sv[r] > med:
                hi.append(risk)
            else:
                lo.append(risk)
        named, p, d = verdict(hi, lo)
        print(f"SCED median = {med}")
        print(f"Relaxed (SCED > median): n={len(hi)}, median risk={median(hi):.4f}")
        print(f"Others: n={len(lo)}, median risk={median(lo):.4f}")
        print(f"Mann-Whitney p={p:.4f}, Cliff's delta={d:.3f} -> {named}")
        if named == "DIFFERENT":
            print("Relaxed plans carry " + ("less" if median(hi) < median(lo) or d < 0 else "more") + " risk.")
        else:
            print("No real difference in risk: the gap is noise.")
    if ri is not None and ci is not None:
        h, t = [], []
        for r in range(len(rows)):
            risk = to_float(get(r, ri))
            if risk is None:
                continue
            c = get(r, ci).lower()
            if c == "heads":
                h.append(risk)
            elif c == "tails":
                t.append(risk)
        coin, p, d = verdict(h, t)
        print(f"Check coin heads (n={len(h)}) vs tails (n={len(t)}): p={p:.4f}, delta={d:.3f} -> {coin}")
    print("RESULT " + json.dumps({"named": named, "coin": coin}))


if __name__ == "__main__":
    main()
