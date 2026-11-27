import sys, json
from ezr import Tbl, csv


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def candidates(vals):
    d = sorted(set(vals))
    if len(d) > 16:
        d = [d[int(i * (len(d) - 1) / 15)] for i in range(16)]
        d = sorted(set(d))
    return d


def score(ys, mask):
    n = len(ys)
    ins = [y for y, m in zip(ys, mask) if m]
    out = [y for y, m in zip(ys, mask) if not m]
    if len(ins) < max(3, n * 0.05) or not out:
        return None
    mu = sum(ys) / n
    mi = sum(ins) / len(ins)
    mo = sum(out) / len(out)
    if mi <= mu:
        return None
    return len(ins) * (mi - mu) ** 2 + len(out) * (mo - mu) ** 2, mi, len(ins)


def main(path, picks):
    tbl = Tbl(csv(path))
    gi = tbl.cols.y[0].at
    rows = [r for r in tbl.rows if is_num(r[gi])]
    ys = [r[gi] for r in rows]
    n = len(ys)
    if n < 4:
        print("Not enough data.")
        print("RESULT " + json.dumps({"factors": []}))
        return
    mu = sum(ys) / n
    ss = sum((y - mu) ** 2 for y in ys) or 1.0
    best = []
    for c in tbl.cols.x:
        at = c.at
        vals = [r[at] for r in rows if r[at] != "?"]
        if not vals:
            continue
        top = None
        if all(is_num(v) for v in vals):
            d = candidates(vals)
            for i in range(len(d)):
                for j in range(i, len(d)):
                    if i == 0 and j == len(d) - 1:
                        continue
                    lo, hi = d[i], d[j]
                    mask = [r[at] != "?" and lo <= r[at] <= hi for r in rows]
                    s = score(ys, mask)
                    if s and (top is None or s[0] > top[0]):
                        top = (s[0], s[1], s[2], lo, hi)
            if top:
                f = ({"column": c.name, "value": top[3]} if top[3] == top[4]
                     else {"column": c.name, "lo": top[3], "hi": top[4]})
        else:
            for v in set(vals):
                mask = [r[at] == v for r in rows]
                s = score(ys, mask)
                if s and (top is None or s[0] > top[0]):
                    top = (s[0], s[1], s[2], v, v)
            if top:
                f = {"column": c.name, "value": top[3]}
        if top:
            best.append((top[0], top[1], top[2], f))
    best.sort(key=lambda t: -t[0])
    best = best[:6]
    print("Knob settings associated with expensive runs (overall mean bill %.4g):" % mu)
    for s, mi, k, f in best:
        if "value" in f:
            desc = "%s = %s" % (f["column"], f["value"])
        else:
            desc = "%s in [%s, %s]" % (f["column"], f["lo"], f["hi"])
        print("%s: %d runs, mean bill %.4g, explains %.1f%% of variance"
              % (desc, k, mi, 100 * s / ss))
    print("RESULT " + json.dumps({"factors": [b[3] for b in best]}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
