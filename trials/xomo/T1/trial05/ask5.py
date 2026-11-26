import csv
import sys
import json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def to_num(s):
    try:
        return float(s)
    except Exception:
        return None


def fmt(v):
    return int(v) if v == int(v) else v


def analyse(header, rows):
    n = len(rows)
    goals = {}
    feats = []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h[-1] in "+-":
            goals[i] = h[-1]
        else:
            feats.append(i)
    # numeric/symbol type per column
    numeric = {i: header[i][0].isupper() for i in feats}
    # goal scores
    scores = [0.0] * n
    used = 0
    for g, sign in goals.items():
        vals = [to_num(r[g]) if g < len(r) else None for r in rows]
        ok = [v for v in vals if v is not None]
        if not ok:
            continue
        lo, hi = min(ok), max(ok)
        if hi == lo:
            continue
        used += 1
        for k, v in enumerate(vals):
            if v is None:
                continue
            z = (v - lo) / (hi - lo)
            if sign == "+":
                z = 1 - z
            scores[k] += z
    order = sorted(range(n), key=lambda k: -scores[k])
    nbad = max(1, n // 4)
    bad = set(order[:nbad])
    nrest = n - nbad

    def score(match):
        b = sum(1 for k in match if k in bad)
        o = len(match) - b
        pb = b / nbad
        po = o / nrest if nrest else 0
        if pb + po == 0:
            return 0, b, o
        s = pb * pb / (pb + po)
        return (s if pb > po else 0), b, o

    results = []
    for c in feats:
        col = [r[c] if c < len(r) else "?" for r in rows]
        best = None
        nums = None
        if numeric[c]:
            nums = [to_num(v) for v in col]
            if all(v is None for v in nums):
                numeric[c] = False
        if numeric[c]:
            d = sorted(set(v for v in nums if v is not None))
            if len(d) > 14:
                d = [d[int(j * (len(d) - 1) / 13)] for j in range(14)]
                d = sorted(set(d))
            for a in range(len(d)):
                for b in range(a, len(d)):
                    lo, hi = d[a], d[b]
                    if a == 0 and b == len(d) - 1:
                        continue
                    m = [k for k, v in enumerate(nums) if v is not None and lo <= v <= hi]
                    s, nb, no = score(m)
                    # prefer simpler (wider) ranges slightly on ties
                    if best is None or s > best[0] + 1e-9:
                        best = (s, {"column": header[c], "lo": fmt(lo), "hi": fmt(hi)}, nb, no)
        else:
            for v in set(col):
                if v == "?":
                    continue
                m = [k for k, x in enumerate(col) if x == v]
                s, nb, no = score(m)
                if best is None or s > best[0] + 1e-9:
                    best = (s, {"column": header[c], "value": v}, nb, no)
        if best and best[0] > 0:
            results.append(best)
    results.sort(key=lambda x: -x[0])
    return results[:6], nbad, n


def main():
    header, rows = load(sys.argv[1])
    res, nbad, n = analyse(header, rows)
    print("Worst %d of %d plans (highest combined normalised effort, months, defects, risk) compared with the rest." % (nbad, n))
    print("Conditions most common among the bad plans:")
    factors = []
    for s, f, nb, no in res:
        if "value" in f:
            d = "%s = %s" % (f["column"], f["value"])
        else:
            d = "%s in [%s, %s]" % (f["column"], f["lo"], f["hi"])
        print("  %s  (bad plans matching: %d of %d; other plans matching: %d of %d)" % (d, nb, nbad, no, n - nbad))
        factors.append(f)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
