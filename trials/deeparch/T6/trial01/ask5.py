import sys, json
from math import sqrt
from ezr import Tbl, csv, Num


def candidates(vals):
    d = sorted(set(vals))
    out = []
    if len(d) <= 8:
        for v in d:
            out.append((v, v))
        for i in range(len(d)):
            for j in range(i + 1, len(d)):
                out.append((d[i], d[j]))
    else:
        s = sorted(vals)
        e = sorted(set(s[min(len(s) - 1, int(q * (len(s) - 1) / 8))] for q in range(9)))
        for i in range(len(e)):
            for j in range(i, len(e)):
                out.append((e[i], e[j]))
    return out


def best_for(col, rows, yat, sd, mu):
    xs = [(r[col.at], r[yat]) for r in rows if r[col.at] != "?" and r[yat] != "?"]
    n = len(xs)
    if n < 10:
        return None
    best = None
    for lo, hi in candidates([x for x, _ in xs]):
        ins = [y for x, y in xs if lo <= x <= hi]
        k = len(ins)
        if k < max(5, 0.05 * n) or k > 0.8 * n:
            continue
        m_in = sum(ins) / k
        score = (m_in - mu) / sd * sqrt(k / n)
        if score > 0 and (best is None or score > best[0]):
            best = (score, lo, hi, m_in, k)
    return best


def main(path, extra):
    t = Tbl(csv(path))
    yat = t.cols.y[0].at
    ys = [r[yat] for r in t.rows if r[yat] != "?"]
    mu = sum(ys) / len(ys)
    sd = sqrt(sum((y - mu) ** 2 for y in ys) / max(1, len(ys) - 1)) or 1.0
    found = []
    for c in t.cols.x:
        if not isinstance(c, Num):
            continue
        b = best_for(c, t.rows, yat, sd, mu)
        if b:
            found.append((b, c))
    found.sort(key=lambda p: -p[0][0])
    print("Overall mean %s: %.4g" % (t.cols.y[0].name, mu))
    print("Knob ranges associated with expensive runs (most important first):")
    factors = []
    for (score, lo, hi, m, k), c in found[:6]:
        print("  %s in [%s, %s]: n=%d mean bill %.4g (score %.3f)"
              % (c.name, lo, hi, k, m, score))
        if lo == hi:
            factors.append({"column": c.name, "value": lo})
        else:
            factors.append({"column": c.name, "lo": lo, "hi": hi})
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
