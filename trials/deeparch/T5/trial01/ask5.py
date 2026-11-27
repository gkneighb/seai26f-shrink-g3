import sys, json
from ezr import csv

def load(path):
    rows = list(csv(path))
    return rows[0], rows[1:]

def bins_for(vals, maxb=30):
    d = sorted(set(vals))
    if len(d) <= maxb:
        return [[v] for v in d]
    out, per = [], len(d) / maxb
    for i in range(maxb):
        chunk = d[int(i * per):int((i + 1) * per)]
        if chunk:
            out.append(chunk)
    return out

def best_interval(xs, flags):
    tot = sum(flags)
    pairs = [(x, f) for x, f in zip(xs, flags) if x != "?"]
    if not pairs or tot == 0:
        return None
    bins = bins_for([p[0] for p in pairs])
    edges = [b[-1] for b in bins]
    import bisect
    cnt = [0] * len(bins)
    hit = [0] * len(bins)
    for x, f in pairs:
        k = min(bisect.bisect_left(edges, x), len(bins) - 1)
        cnt[k] += 1
        hit[k] += f
    n = len(pairs)
    base = tot / n
    best = None
    for i in range(len(bins)):
        c = h = 0
        for j in range(i, len(bins)):
            c += cnt[j]; h += hit[j]
            if c == 0 or (i == 0 and j == len(bins) - 1):
                continue
            prec, rec = h / c, h / tot
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
            if prec / base < 1.25:
                continue
            if best is None or f1 > best[0]:
                best = (f1, bins[i][0], bins[j][-1], prec, rec, prec / base)
    return best

def main():
    header, rows = load(sys.argv[1])
    gi = len(header) - 1
    ys = [r[gi] for r in rows]
    if len(sys.argv) > 2:
        sel = {int(a) for a in sys.argv[2:]}
        flags = [1 if i in sel else 0 for i in range(len(rows))]
        print("focus rows:", len(sel))
    else:
        s = sorted(ys)
        cut = s[int(len(s) * 0.75)]
        flags = [1 if y >= cut else 0 for y in ys]
        print("expensive = %s >= %.4g (top quarter, %d of %d runs)" %
              (header[gi], cut, sum(flags), len(rows)))
    res = []
    for ci, name in enumerate(header[:gi]):
        if name.endswith("X"):
            continue
        b = best_interval([r[ci] for r in rows], flags)
        if b:
            res.append((b, name))
    res.sort(key=lambda t: -t[0][0])
    factors = []
    for (f1, lo, hi, prec, rec, lift), name in res[:6]:
        print("%-22s %s..%s  precision %.2f recall %.2f lift %.2f" %
              (name, lo, hi, prec, rec, lift))
        if lo == hi:
            factors.append({"column": name, "value": lo})
        else:
            factors.append({"column": name, "lo": lo, "hi": hi})
    print("RESULT " + json.dumps({"factors": factors}))

if __name__ == "__main__":
    main()
