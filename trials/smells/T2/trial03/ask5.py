import sys
import json
import bisect

from ask1 import load, num
from ask2 import feature_columns, GOALS


def smelly_flags(header, rows):
    col = {h: i for i, h in enumerate(header)}
    gi = [col[g] for g in GOALS if g in col]
    flags = []
    for row in rows:
        ys = [num(row[i]) if i < len(row) else None for i in gi]
        if not ys or all(v is None for v in ys):
            flags.append(None)
        else:
            flags.append(1 if any(v == 1 for v in ys if v is not None) else 0)
    return flags


def best_interval(xs, ys, base):
    pairs = sorted((x, y) for x, y in zip(xs, ys) if x is not None and y is not None)
    if len(pairs) < 10:
        return None
    vals = [p[0] for p in pairs]
    if vals[0] == vals[-1]:
        return None
    pref = [0]
    for _, y in pairs:
        pref.append(pref[-1] + y)
    n = len(pairs)
    uniq = sorted(set(vals))
    if len(uniq) <= 25:
        cands = uniq
    else:
        cands = sorted(set(vals[min(n - 1, int(q / 20 * (n - 1)))] for q in range(21)))
    min_n = max(5, int(0.02 * n))
    best = None
    for a in range(len(cands)):
        for b in range(a, len(cands)):
            lo, hi = cands[a], cands[b]
            i = bisect.bisect_left(vals, lo)
            j = bisect.bisect_right(vals, hi)
            m = j - i
            if m < min_n:
                continue
            p = (pref[j] - pref[i]) / m
            if p <= base:
                continue
            score = m * (p - base) ** 2 / (base * (1 - base))
            if best is None or score > best[0]:
                best = (score, lo, hi, m, p)
    return best


def analyse(header, rows):
    flags = smelly_flags(header, rows)
    labelled = [r for r, f in enumerate(flags) if f is not None]
    if not labelled:
        return [], 0.0
    base = sum(flags[r] for r in labelled) / len(labelled)
    if base <= 0 or base >= 1:
        return [], base
    out = []
    for i in feature_columns(header):
        xs = [num(rows[r][i]) if i < len(rows[r]) else None for r in labelled]
        ys = [flags[r] for r in labelled]
        b = best_interval(xs, ys, base)
        if b:
            out.append((b[0], header[i], b[1], b[2], b[3], b[4]))
    out.sort(key=lambda t: -t[0])
    return out, base


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    res, base = analyse(header, rows)
    top = res[:6]
    print(f"Overall, {base:.1%} of methods are smelly (Is_LM+ or Is_FE+). "
          "Metric ranges that most concentrate the smell:")
    factors = []
    for score, name, lo, hi, m, p in top:
        if lo == hi:
            desc = f"{name} = {lo:g}"
            factors.append({"column": name, "value": lo})
        else:
            desc = f"{name} in [{lo:g}, {hi:g}]"
            factors.append({"column": name, "lo": lo, "hi": hi})
        print(f"  {desc}: {p:.1%} smelly among {m} methods (base {base:.1%})")
    if not top:
        print("  No metric clearly separates smelly methods.")
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
