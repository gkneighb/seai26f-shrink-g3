import sys
import json
import math

from ask1 import load, to_num


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    r = [0.0] * len(values)
    i = 0
    tie_term = 0.0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    return r, tie_term


def compare(a, b):
    """Mann-Whitney U (tie-corrected) plus Cliff's delta."""
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return 1.0, 0.0
    allv = a + b
    r, tie = ranks(allv)
    r1 = sum(r[:n1])
    u1 = r1 - n1 * (n1 + 1) / 2.0
    n = n1 + n2
    mu = n1 * n2 / 2.0
    var = n1 * n2 / 12.0 * ((n + 1) - tie / (n * (n - 1)))
    if var <= 0:
        return 1.0, 0.0
    z = (u1 - mu) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    delta = 2.0 * u1 / (n1 * n2) - 1.0
    return p, delta


def verdict(a, b):
    p, delta = compare(a, b)
    same = not (p < 0.05 and abs(delta) >= 0.147)
    return ("SAME" if same else "DIFFERENT"), p, delta


def col_index(header, name):
    for i, h in enumerate(header):
        if h == name:
            return i
    return None


def get(row, i):
    return row[i] if i < len(row) else "?"


def analyse(path):
    header, data = load(path)
    ri = col_index(header, "RISKS-")
    si = col_index(header, "SCED")
    ci = col_index(header, "coin")
    out = {"named": "SAME", "coin": "SAME"}
    if ri is None:
        return out
    if si is not None:
        sced = {}
        for r, row in enumerate(data):
            v = to_num(get(row, si))
            if v is not None:
                sced[r] = v
        vals = sorted(sced.values())
        if vals:
            m = len(vals)
            med = vals[m // 2] if m % 2 else (vals[m // 2 - 1] + vals[m // 2]) / 2.0
            hi, lo = [], []
            for r, v in sced.items():
                x = to_num(get(data[r], ri))
                if x is None:
                    continue
                (hi if v > med else lo).append(x)
            res, p, d = verdict(hi, lo)
            out["named"] = res
            print(f"SCED median {med}: relaxed (above) n={len(hi)}, others n={len(lo)}")
            if hi and lo:
                print(f"mean RISKS- relaxed {sum(hi)/len(hi):.3f}, others {sum(lo)/len(lo):.3f}")
            print(f"Mann-Whitney p={p:.4f}, Cliff's delta={d:.3f} -> {res}")
    if ci is not None:
        h, t = [], []
        for row in data:
            x = to_num(get(row, ri))
            if x is None:
                continue
            c = get(row, ci).lower()
            if c == "heads":
                h.append(x)
            elif c == "tails":
                t.append(x)
        res, p, d = verdict(h, t)
        out["coin"] = res
        print(f"Coin check: heads n={len(h)}, tails n={len(t)}, p={p:.4f}, delta={d:.3f} -> {res}")
    return out


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    out = analyse(sys.argv[1])
    if out["named"] == "SAME":
        print("Relaxed-schedule plans do not carry meaningfully different risk: folklore not supported.")
    else:
        print("Relaxed-schedule plans differ in risk from the others.")
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
