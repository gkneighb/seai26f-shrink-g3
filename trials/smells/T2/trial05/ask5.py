import sys
import json
from ask1 import load, num
from ask2 import val, is_missing


def gini(n, p):
    if n == 0:
        return 0.0
    r = p / n
    return 2 * r * (1 - r)


def best_for_column(vals, y):
    N = len(vals)
    P = sum(y)
    uniq = sorted(set(vals))
    if len(uniq) < 2:
        return None
    if len(uniq) <= 12:
        cands = list(uniq)
    else:
        cands = sorted({uniq[min(len(uniq) - 1, int(len(uniq) * q / 40))] for q in range(1, 40)})
    ranges = []
    mn, mx = uniq[0], uniq[-1]
    for t in cands:
        ranges.append((t, mx))
        ranges.append((mn, t))
    if len(uniq) <= 4:
        for t in uniq:
            ranges.append((t, t))
    base = gini(N, P)
    best = None
    for lo, hi in ranges:
        n1 = p1 = 0
        for v, yy in zip(vals, y):
            if lo <= v <= hi:
                n1 += 1
                p1 += yy
        n0, p0 = N - n1, P - p1
        if n1 == 0 or n0 == 0:
            continue
        if p1 / n1 <= p0 / n0:
            continue
        gain = base - (n1 * gini(n1, p1) + n0 * gini(n0, p0)) / N
        if best is None or gain > best[0]:
            best = (gain, lo, hi, n1, p1)
    return best


def analyse(header, rows):
    goals = [i for i, h in enumerate(header) if h in ("Is_LM+", "Is_FE+")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h[:1].isupper()]
    use = [r for r in rows if goals and all(g < len(r) and not is_missing(r[g]) for g in goals)]
    y = [1 if any(val(r[g]) >= 1 for g in goals) else 0 for r in use]
    N = len(use)
    P = sum(y)
    base = P / N if N else 0
    res = []
    for i in feats:
        vals = [val(r[i]) if i < len(r) and not is_missing(r[i]) else 0.0 for r in use]
        b = best_for_column(vals, y)
        if b:
            res.append((b[0], i, b))
    res.sort(key=lambda t: -t[0])
    factors = []
    print(f"{P} of {N} methods are smelly (Long Method or Feature Envy), base rate {base:.3f}.")
    print("Metrics that best separate smelly from clean methods (most important first):")
    for gain, i, (g, lo, hi, n1, p1) in res[:6]:
        name = header[i]
        uniq_vals = {val(r[i]) for r in use if i < len(r)}
        rate = p1 / n1
        if lo == hi:
            raw = None
            for r in use:
                if i < len(r) and val(r[i]) == lo:
                    raw = r[i]
                    break
            v = lo
            if raw is not None and raw.strip().lower() in ("true", "false"):
                v = raw.strip()
            elif float(lo).is_integer():
                v = int(lo)
            factors.append({"column": name, "value": v})
            desc = f"= {v}"
        else:
            a = int(lo) if float(lo).is_integer() else lo
            b = int(hi) if float(hi).is_integer() else hi
            factors.append({"column": name, "lo": a, "hi": b})
            desc = f"in [{a}, {b}]"
        print(f"  {name} {desc}: smell rate {rate:.3f} (n={n1}), gain={gain:.4f}")
    return factors


def main():
    header, rows = load(sys.argv[1])
    factors = analyse(header, rows)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
