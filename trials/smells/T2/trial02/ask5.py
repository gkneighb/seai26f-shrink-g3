import sys
import json

from ask1 import load, num
from ask2 import fnum, setup


def best_for_column(vals, labels, base):
    pairs = [(v, l) for v, l in zip(vals, labels) if v is not None]
    if not pairs:
        return None
    uniq = sorted(set(v for v, _ in pairs))
    if len(uniq) < 2:
        return None
    if len(uniq) > 40:
        cand = sorted(set(uniq[int(q * (len(uniq) - 1) / 40)] for q in range(41)))
    else:
        cand = uniq
    mn, mx = uniq[0], uniq[-1]
    ranges = []
    for t in cand:
        ranges.append((t, mx))
        ranges.append((mn, t))
    if len(uniq) <= 10:
        for t in uniq:
            ranges.append((t, t))
    best = None
    for lo, hi in ranges:
        n = k = 0
        for v, l in pairs:
            if lo <= v <= hi:
                n += 1
                k += l
        if n < 5 or n == len(pairs):
            continue
        rate = k / n
        score = (rate - base) * (n ** 0.5)
        if best is None or score > best[0]:
            best = (score, lo, hi, n, rate)
    return best


def analyse(path):
    header, rows = load(path)
    goals, feats = setup(header)
    data = []
    for r in rows:
        gs = [num(r[g]) if g < len(r) else None for g in goals]
        if any(x is None for x in gs):
            continue
        data.append((r, 1 if any(gs) else 0))
    if not data:
        return header, []
    base = sum(l for _, l in data) / len(data)
    labels = [l for _, l in data]
    res = []
    for i in feats:
        vals = [fnum(r[i]) if i < len(r) else None for r, _ in data]
        b = best_for_column(vals, labels, base)
        if b and b[0] > 0:
            res.append((b[0], header[i], b[1], b[2], b[3], b[4]))
    res.sort(key=lambda t: -t[0])
    return base, res[:6]


def fmt(x):
    return int(x) if float(x).is_integer() else round(x, 4)


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    base, res = analyse(sys.argv[1])
    print(f"Metrics that best separate smelly methods (Is_LM+ or Is_FE+) "
          f"from the rest; overall smelly rate {base if not res and not isinstance(base, float) else round(base, 3)}.")
    factors = []
    for score, name, lo, hi, n, rate in res:
        lo, hi = fmt(lo), fmt(hi)
        print(f"{name} in [{lo}, {hi}]: {n} methods, smelly rate {rate:.2f}")
        if lo == hi:
            factors.append({"column": name, "value": lo})
        else:
            factors.append({"column": name, "lo": lo, "hi": hi})
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
