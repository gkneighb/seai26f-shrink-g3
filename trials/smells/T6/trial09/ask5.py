import sys, json
from bisect import bisect_left, bisect_right
from math import log2
from ezr import Tbl, csv, Num


def load(path):
    return Tbl(csv(path))


def select(argv, n):
    sel = []
    for a in argv[2:]:
        for p in a.replace(",", " ").split():
            try:
                k = int(p)
            except ValueError:
                continue
            if 0 <= k < n:
                sel.append(k)
    return sel or list(range(n))


def H(s, n):
    if n <= 0:
        return 0.0
    p = s / n
    if p <= 0 or p >= 1:
        return 0.0
    return -p * log2(p) - (1 - p) * log2(1 - p)


def gain(sin, nin, S, N):
    nout, sout = N - nin, S - sin
    return H(S, N) - (nin / N * H(sin, nin) + nout / N * H(sout, nout))


def best_numeric(pairs, S, N):
    pairs.sort(key=lambda p: p[0])
    xs = [p[0] for p in pairs]
    pre = [0]
    for _, y in pairs:
        pre.append(pre[-1] + y)
    uniq = sorted(set(xs))
    if len(uniq) > 25:
        cands = sorted(set(uniq[min(len(uniq) - 1, int(i * len(uniq) / 25))]
                           for i in range(26)) | {uniq[0], uniq[-1]})
    else:
        cands = uniq
    base = S / N
    best = None
    minn = max(5, N // 100)
    for a in range(len(cands)):
        for b in range(a, len(cands)):
            lo, hi = cands[a], cands[b]
            i, j = bisect_left(xs, lo), bisect_right(xs, hi)
            nin = j - i
            if nin < minn or nin >= N:
                continue
            sin = pre[j] - pre[i]
            if sin / nin <= base:
                continue
            g = gain(sin, nin, S, N)
            if best is None or g > best[0]:
                best = (g, lo, hi, sin / nin, nin)
    return best


def main(argv):
    t = load(argv[1])
    names = t.cols.names
    idx = select(argv, len(t.rows))
    gl = [y.at for y in t.cols.y]
    data = []
    for k in idx:
        r = t.rows[k]
        if any(r[g] == "?" for g in gl):
            continue
        data.append((r, 1 if any(r[g] == 1 for g in gl) else 0))
    N = len(data)
    S = sum(y for _, y in data)
    results = []
    if N and 0 < S < N:
        for c in t.cols.x:
            pairs = []
            for r, y in data:
                v = r[c.at]
                if v == "?":
                    continue
                if isinstance(v, bool):
                    v = int(v)
                pairs.append((v, y))
            if len(pairs) < 10:
                continue
            Sc = sum(y for _, y in pairs)
            Nc = len(pairs)
            if Sc == 0 or Sc == Nc:
                continue
            if isinstance(c, Num):
                b = best_numeric(pairs, Sc, Nc)
                if b:
                    results.append((b[0], c.name, b[1], b[2], b[3], b[4]))
            else:
                cnt = {}
                for v, y in pairs:
                    a = cnt.setdefault(v, [0, 0])
                    a[0] += 1
                    a[1] += y
                for v, (n, s) in cnt.items():
                    if n >= 5 and s / n > Sc / Nc:
                        results.append((gain(s, n, Sc, Nc), c.name, v, v,
                                        s / n, n))
    results.sort(key=lambda r: -r[0])
    print("Smelly methods (either smell): %d of %d (%.1f%%)" %
          (S, N, 100.0 * S / N if N else 0))
    factors = []
    for g, name, lo, hi, rate, n in results[:6]:
        if lo == hi:
            factors.append({"column": name, "value": lo})
            print("%s == %s: smell rate %.2f (n=%d), gain %.3f" %
                  (name, lo, rate, n, g))
        else:
            factors.append({"column": name, "lo": lo, "hi": hi})
            print("%s in [%s, %s]: smell rate %.2f (n=%d), gain %.3f" %
                  (name, lo, hi, rate, n, g))
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main(sys.argv)
