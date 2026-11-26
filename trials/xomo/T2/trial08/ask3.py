import sys
import json
import math
from statistics import median, mean

from ask1 import load, to_num


def mann_whitney(a, b):
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return 1.0, 0.0
    allv = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    n = n1 + n2
    ranks = [0.0] * n
    tie_term = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and allv[j + 1][0] == allv[i][0]:
            j += 1
        r = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            ranks[k] = r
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
    delta = 2 * u1 / (n1 * n2) - 1
    return p, delta


def verdict(a, b, label):
    p, delta = mann_whitney(a, b)
    diff = p < 0.05 and abs(delta) >= 0.147
    if a and b:
        print(f"{label}: n={len(a)} vs {len(b)}; mean risk {mean(a):.4f} vs {mean(b):.4f}; "
              f"median {median(a):.4f} vs {median(b):.4f}; p={p:.4f}; Cliff's delta={delta:.3f} "
              f"-> {'DIFFERENT' if diff else 'SAME'}")
    else:
        print(f"{label}: not enough data -> SAME")
    return "DIFFERENT" if diff else "SAME"


def find_col(header, name):
    for i, h in enumerate(header):
        if h == name:
            return i
    return None


def analyse(path):
    header, data = load(path)
    ri = find_col(header, "RISKS-")
    si = find_col(header, "SCED")
    ci = find_col(header, "coin")

    def get(row, i):
        return row[i] if i is not None and i < len(row) else "?"

    named = "SAME"
    if ri is not None and si is not None:
        sv = [to_num(get(r, si)) for r in data]
        known = [v for v in sv if v is not None]
        if known:
            med = median(known)
            hi, lo = [], []
            for r, s in zip(data, sv):
                x = to_num(get(r, ri))
                if x is None or s is None:
                    continue
                (hi if s > med else lo).append(x)
            print(f"SCED median = {med}. Relaxed half = SCED above median.")
            named = verdict(hi, lo, "Relaxed (SCED > median) vs others, RISKS-")
            if named == "DIFFERENT":
                if hi and lo and mean(hi) < mean(lo):
                    print("Relaxed schedules do carry lower risk.")
                else:
                    print("The groups differ, but relaxed schedules do not carry lower risk.")
            else:
                print("No real difference in risk: the 'relaxed is safer' claim is not supported.")

    coin = "SAME"
    if ri is not None and ci is not None:
        h, t = [], []
        for r in data:
            x = to_num(get(r, ri))
            c = get(r, ci).lower()
            if x is None:
                continue
            if c == "heads":
                h.append(x)
            elif c == "tails":
                t.append(x)
        coin = verdict(h, t, "Check: coin heads vs tails, RISKS-")

    print("RESULT " + json.dumps({"named": named, "coin": coin}))


def main():
    analyse(sys.argv[1])


if __name__ == "__main__":
    main()
