import sys, json
from ezr import csv


def load(path):
    rows = list(csv(path))
    return rows[0], rows[1:]


def candidates(vals, k=10):
    u = sorted(set(vals))
    if len(u) <= k:
        return u
    s = sorted(vals)
    out = sorted({s[int(i * (len(s) - 1) / (k - 1))] for i in range(k)})
    return out


def best_range(xs, hot, base):
    cs = candidates(xs)
    n = len(xs)
    best = None
    for i in range(len(cs)):
        for j in range(i, len(cs)):
            lo, hi = cs[i], cs[j]
            if i == 0 and j == len(cs) - 1:
                continue
            ins = [h for x, h in zip(xs, hot) if lo <= x <= hi]
            m = len(ins)
            if m < max(3, 0.05 * n):
                continue
            prec = sum(ins) / m
            lift = prec - base
            score = lift * (m ** 0.5)
            if best is None or score > best[0]:
                best = (score, lo, hi, prec, m)
    return best


def main():
    path = sys.argv[1]
    names, rows = load(path)
    rows = [r for r in rows if len(r) == len(names)]
    yi = len(names) - 1
    ys = [r[yi] for r in rows]
    if len(sys.argv) > 2:
        sel = {int(a) for a in sys.argv[2:]}
        hot = [1 if i in sel else 0 for i in range(len(rows))]
        print("focus rows:", sorted(sel))
    else:
        s = sorted(ys)
        cut = s[int(0.75 * (len(s) - 1))]
        hot = [1 if y > cut else 0 for y in ys]
        print("expensive = bill > %.4g (top quarter)" % cut)
    base = sum(hot) / len(hot)
    print("base rate %.2f, %d rows" % (base, len(rows)))
    res = []
    for c in range(yi):
        xs = [r[c] for r in rows]
        if any(not isinstance(x, (int, float)) for x in xs):
            continue
        b = best_range(xs, hot, base)
        if b and b[0] > 0:
            res.append((b, names[c]))
    res.sort(key=lambda t: -t[0][0])
    factors = []
    for (score, lo, hi, prec, m), name in res[:6]:
        print("%s in [%s, %s]: %.0f%% expensive (%d rows) vs base %.0f%%"
              % (name, lo, hi, 100 * prec, m, 100 * base))
        if lo == hi:
            factors.append({"column": name, "value": lo})
        else:
            factors.append({"column": name, "lo": lo, "hi": hi})
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
