import sys
from ezr import csv, Tbl


def load(path):
    rows = list(csv(path))
    return Tbl(rows)


def best_range(vals, flags, base):
    distinct = sorted(set(vals))
    if len(distinct) > 20:
        srt = sorted(vals)
        n = len(srt)
        cands = sorted(set(srt[min(n - 1, k * n // 20)] for k in range(21)) | {srt[-1]})
    else:
        cands = distinct
    n = len(vals)
    best = None
    for i in range(len(cands)):
        for j in range(i, len(cands)):
            lo, hi = cands[i], cands[j]
            inn = [f for v, f in zip(vals, flags) if lo <= v <= hi]
            if len(inn) < max(3, 0.05 * n):
                continue
            rate = sum(inn) / len(inn)
            score = (rate - base) * (len(inn) / n) ** 0.5
            if best is None or score > best[0]:
                best = (score, lo, hi, rate, len(inn))
    return best


def main(path, picked):
    t = load(path)
    names = t.cols.names
    gat = len(names) - 1
    rows = t.rows
    ys = [r[gat] for r in rows]
    if picked:
        sel = set(picked)
        flags = [1 if i in sel else 0 for i in range(len(rows))]
    else:
        cut = sorted(ys)[int(0.75 * len(ys))]
        flags = [1 if y >= cut else 0 for y in ys]
    base = sum(flags) / len(flags)
    print("rows=%d expensive=%d base rate=%.2f" % (len(rows), sum(flags), base))
    out = []
    for c in t.cols.x:
        vals = [r[c.at] for r in rows]
        if any(not isinstance(v, (int, float)) for v in vals):
            continue
        b = best_range(vals, flags, base)
        if b and b[0] > 0:
            out.append((b, c.name))
    out.sort(key=lambda z: -z[0][0])
    factors = []
    for (score, lo, hi, rate, n), name in out[:6]:
        print("%s in [%s, %s]: %.0f%% expensive (n=%d, base %.0f%%)"
              % (name, lo, hi, 100 * rate, n, 100 * base))
        if lo == hi:
            factors.append({"column": name, "value": lo})
        else:
            factors.append({"column": name, "lo": lo, "hi": hi})
    import json
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0], [int(a) for a in args[1:]])
