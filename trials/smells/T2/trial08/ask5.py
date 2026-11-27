import sys
import json
import math

from ask1 import load, num


def label_rows(header, rows):
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    labs = []
    for r in rows:
        vals = []
        for g in goals:
            v = num(r[g]) if g < len(r) and r[g].strip() != "?" else None
            vals.append(v)
        if not goals or any(v is None for v in vals):
            labs.append(None)
        else:
            labs.append(1 if any(v > 0 for v in vals) else 0)
    return goals, labs


def best_for_column(vals, base):
    # vals: list of (x, label)
    xs = sorted(set(x for x, _ in vals))
    if len(xs) < 2:
        return None
    cands = []
    if len(xs) <= 25:
        thr = xs
    else:
        srt = sorted(x for x, _ in vals)
        thr = sorted(set(srt[int(q / 40 * (len(srt) - 1))] for q in range(1, 40)))
    for t in thr:
        cands.append((t, t))
        cands.append((t, xs[-1]))
        cands.append((xs[0], t))
    best = None
    for lo, hi in cands:
        if lo == xs[0] and hi == xs[-1]:
            continue
        n = k = 0
        for x, l in vals:
            if lo <= x <= hi:
                n += 1
                k += l
        if n < 5:
            continue
        r = k / n
        if r <= base:
            continue
        s = (r - base) * math.sqrt(n)
        if best is None or s > best[0]:
            best = (s, lo, hi, n, r)
    return best


def analyse(header, rows):
    goals, labs = label_rows(header, rows)
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i, h in enumerate(header)
             if i not in goals and i not in ignore and h[:1].isupper()]
    known = [l for l in labs if l is not None]
    if not known:
        return [], 0.0
    base = sum(known) / len(known)
    found = []
    for i in feats:
        vals = []
        for r, l in zip(rows, labs):
            if l is None or i >= len(r):
                continue
            x = num(r[i])
            if x is None:
                continue
            vals.append((x, l))
        if not vals:
            continue
        b = best_for_column(vals, base)
        if b:
            found.append((b[0], i, b))
    found.sort(key=lambda t: -t[0])
    return found[:6], base


def fmt(v):
    return int(v) if float(v).is_integer() else round(v, 4)


def main():
    header, rows = load(sys.argv[1])
    top, base = analyse(header, rows)
    factors = []
    print(f"Baseline smelly rate (Is_LM+ or Is_FE+): {base:.3f}")
    print("Metrics/ranges most associated with smelly methods:")
    for s, i, (sc, lo, hi, n, r) in top:
        if lo == hi:
            factors.append({"column": header[i], "value": fmt(lo)})
            desc = f"= {fmt(lo)}"
        else:
            factors.append({"column": header[i], "lo": fmt(lo), "hi": fmt(hi)})
            desc = f"in [{fmt(lo)}, {fmt(hi)}]"
        print(f"  {header[i]} {desc}: {n} methods, smelly rate {r:.3f}")
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
