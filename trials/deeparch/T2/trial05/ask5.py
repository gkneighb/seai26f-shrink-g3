import sys
import json
import math
from ask1 import load, to_num

GOAL = "Aws-theano-"


def num(x):
    return int(x) if float(x).is_integer() else x


def tstat(n1, s1, q1, n2, s2, q2):
    if n1 < 3 or n2 < 3:
        return -1e9
    m1, m2 = s1 / n1, s2 / n2
    v1 = max(q1 / n1 - m1 * m1, 0) * n1 / (n1 - 1)
    v2 = max(q2 / n2 - m2 * m2, 0) * n2 / (n2 - 1)
    se = math.sqrt(v1 / n1 + v2 / n2) or 1e-12
    return (m1 - m2) / se


def best_for_column(vals, goals, maxfrac=0.6):
    """vals: list of numbers; returns (score, lo, hi, n_in, mean_in)."""
    distinct = sorted(set(vals))
    if len(distinct) < 2:
        return None
    if len(distinct) > 10:
        k = 10
        groups = [distinct[i * len(distinct) // k:(i + 1) * len(distinct) // k] for i in range(k)]
    else:
        groups = [[d] for d in distinct]
    gidx = {}
    for gi, g in enumerate(groups):
        for d in g:
            gidx[d] = gi
    m = len(groups)
    cn = [0] * m
    cs = [0.0] * m
    cq = [0.0] * m
    for v, g in zip(vals, goals):
        i = gidx[v]
        cn[i] += 1
        cs[i] += g
        cq[i] += g * g
    N, S, Q = sum(cn), sum(cs), sum(cq)
    best = None
    for i in range(m):
        n = s = q = 0
        for j in range(i, m):
            n += cn[j]
            s += cs[j]
            q += cq[j]
            if n > maxfrac * N:
                break
            t = tstat(n, s, q, N - n, S - s, Q - q)
            if best is None or t > best[0]:
                best = (t, groups[i][0], groups[j][-1], n, s / n)
    return best


def analyse(path):
    header, rows = load(path)
    gi = header.index(GOAL)
    data = []
    for r in rows:
        if len(r) <= gi:
            continue
        g = to_num(r[gi])
        if g is None:
            continue
        data.append((r, g))
    goals = [g for _, g in data]
    if len(goals) < 8:
        print("Not enough data")
        return []
    sg = sorted(goals)
    thr = sg[(3 * len(sg)) // 4]
    print("Rows with a bill: %d; expensive = bill >= %.4f (top quarter)" % (len(goals), thr))
    cands = []
    for j, name in enumerate(header):
        if j == gi:
            continue
        raw = [(r[j].strip() if j < len(r) else "?", g) for r, g in data]
        raw = [(v, g) for v, g in raw if v not in ("?", "")]
        if len(raw) < 8:
            continue
        nums = [to_num(v) for v, _ in raw]
        if all(x is not None for x in nums):
            res = best_for_column(nums, [g for _, g in raw])
            if res is None:
                continue
            t, lo, hi, n, mean = res
            cands.append((t, name, lo, hi, n, mean))
        else:
            # categorical
            tot_n = len(raw)
            S = sum(g for _, g in raw)
            Q = sum(g * g for _, g in raw)
            for val in set(v for v, _ in raw):
                gs = [g for v, g in raw if v == val]
                n = len(gs)
                s = sum(gs)
                q = sum(g * g for g in gs)
                t = tstat(n, s, q, tot_n - n, S - s, Q - q)
                cands.append((t, name, val, None, n, s / n))
    cands.sort(key=lambda c: -c[0])
    factors = []
    print("Knob settings most associated with high bills:")
    for t, name, lo, hi, n, mean in cands:
        if t < 3 or len(factors) >= 6:
            break
        if hi is None:
            factors.append({"column": name, "value": lo})
            desc = "= %s" % lo
        elif lo == hi:
            factors.append({"column": name, "value": num(lo)})
            desc = "= %s" % lo
        else:
            factors.append({"column": name, "lo": num(lo), "hi": num(hi)})
            desc = "in [%s, %s]" % (lo, hi)
        print(" %s %s: n=%d mean bill %.4f (t=%.1f)" % (name, desc, n, mean, t))
    if not factors:
        print(" none stand out clearly")
    return factors


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    factors = analyse(sys.argv[1])
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
