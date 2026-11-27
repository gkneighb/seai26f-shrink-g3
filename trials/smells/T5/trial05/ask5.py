import sys, json
from math import log2
from ezr import csv, Tbl


def ent(p):
    return 0 if p <= 0 or p >= 1 else -p*log2(p) - (1-p)*log2(1-p)


def best_cut(xs, ss, base):
    pairs = sorted(zip(xs, ss))
    vals = sorted(set(x for x, _ in pairs))
    if len(vals) < 2:
        return None
    cands = vals if len(vals) <= 25 else [vals[int(i*(len(vals)-1)/24)] for i in range(25)]
    n = len(pairs)
    best = None
    for t in sorted(set(cands)):
        if t == vals[-1]:
            continue
        L = [s for x, s in pairs if x <= t]
        R = [s for x, s in pairs if x > t]
        if len(L) < 3 or len(R) < 3:
            continue
        pl, pr = sum(L)/len(L), sum(R)/len(R)
        gain = base - (len(L)*ent(pl) + len(R)*ent(pr))/n
        nxt = min(x for x, _ in pairs if x > t)
        if pl >= pr:
            side = (vals[0], t, pl, len(L))
        else:
            side = (nxt, vals[-1], pr, len(R))
        if best is None or gain > best[0]:
            best = (gain, side, pl, pr)
    return best


def main(path):
    rows = list(csv(path))
    names, data = rows[0], rows[1:]
    tbl = Tbl([names] + data)
    ys = [c.at for c in tbl.cols.y]
    labels = []
    for r in data:
        labels.append(1 if any(r[a] != "?" and r[a] > 0.5 for a in ys) else 0)
    n = len(data)
    base_p = sum(labels)/max(n, 1)
    print("rows=%d smelly=%d (%.1f%%)" % (n, sum(labels), 100*base_p))
    res = []
    for c in tbl.cols.x:
        xs, ss = [], []
        for r, s in zip(data, labels):
            v = r[c.at]
            if v != "?" and not isinstance(v, str):
                xs.append(v); ss.append(s)
        if len(xs) < 6:
            continue
        b = best_cut(xs, ss, ent(sum(ss)/len(ss)))
        if b and b[0] > 0:
            res.append((b[0], c.name, b[1]))
    res.sort(key=lambda t: -t[0])
    out = []
    print("Metrics that best separate smelly methods:")
    for g, name, (lo, hi, rate, cnt) in res[:6]:
        print("  %-40s in [%s, %s]: smell rate %.2f (n=%d, base %.2f), gain %.3f"
              % (name, lo, hi, rate, cnt, base_p, g))
        out.append({"column": name, "lo": lo, "hi": hi})
    print("RESULT " + json.dumps({"factors": out}))


if __name__ == "__main__":
    main(sys.argv[1])
