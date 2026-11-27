import sys, math, json
from bisect import bisect_left
from ezr import csv


def load(path):
    rows = list(csv(path))
    return rows[0], rows[1:]


def bins_for(vals, maxb=30):
    u = sorted(set(vals))
    if len(u) <= maxb:
        return u
    edges = [u[int(k * (len(u) - 1) / (maxb - 1))] for k in range(maxb)]
    return sorted(set(edges))


def best_interval(vals, exp, p_all):
    N = len(vals)
    numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals)
    if numeric:
        edges = bins_for(vals)
        idx = [bisect_left(edges, v) for v in vals]
    else:
        edges = sorted(set(map(str, vals)))
        idx = [edges.index(str(v)) for v in vals]
    k = max(idx) + 1
    cnt = [0] * k; ex = [0] * k
    lo = [math.inf] * k; hi = [-math.inf] * k
    for v, i, e in zip(vals, idx, exp):
        cnt[i] += 1; ex[i] += e
        if numeric:
            lo[i] = min(lo[i], v); hi[i] = max(hi[i], v)
        else:
            lo[i] = hi[i] = v
    minn = max(5, int(0.03 * N))
    best = None
    for i in range(k):
        c = e = 0
        for j in range(i, k):
            c += cnt[j]; e += ex[j]
            if c < minn or c == N or c == 0:
                continue
            s = (e / c - p_all) * math.sqrt(c)
            if best is None or s > best[0]:
                best = (s, lo[i], hi[j], c, e / c)
    return best


def main():
    path = sys.argv[1]
    sel = [int(a) for a in sys.argv[2:]]
    names, rows = load(path)
    gi = len(names) - 1
    for j, n in enumerate(names):
        if n.endswith("-") or n.endswith("+"):
            gi = j
    ys = [r[gi] for r in rows]
    if sel:
        S = set(sel)
        exp = [1 if i in S else 0 for i in range(len(rows))]
    else:
        s = sorted(ys)
        thr = s[int(0.75 * (len(s) - 1))]
        exp = [1 if y > thr else 0 for y in ys]
    p_all = sum(exp) / len(exp)
    print("rows: %d, expensive: %d (%s)" % (len(rows), sum(exp),
          "given rows" if sel else "top quartile of " + names[gi]))
    res = []
    for j, n in enumerate(names):
        if j == gi or n.endswith("X"):
            continue
        vals = [r[j] for r in rows]
        b = best_interval(vals, exp, p_all)
        if b and b[0] > 0:
            res.append((b[0], n, b))
    res.sort(key=lambda t: -t[0])
    out = []
    if res:
        top = res[0][0]
        for s, n, b in res[:6]:
            if s < 0.3 * top:
                continue
            _, lo, hi, c, p = b
            print("%-22s %s..%s  rows=%d  expensive share=%.2f (base %.2f)"
                  % (n, lo, hi, c, p, p_all))
            if lo == hi:
                out.append({"column": n, "value": lo})
            else:
                out.append({"column": n, "lo": lo, "hi": hi})
    print("RESULT " + json.dumps({"factors": out}))


if __name__ == "__main__":
    main()
