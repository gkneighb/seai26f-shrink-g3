import sys
import json
import math

from ask1 import load, to_num
from ask2 import build

GOAL = "Aws-theano-"


def bins_for(vals):
    d = sorted(set(vals))
    if len(d) <= 12:
        return [[v] for v in d]
    n = 10
    bins = []
    per = len(d) / n
    for b in range(n):
        chunk = d[int(round(b * per)):int(round((b + 1) * per))]
        if chunk:
            bins.append(chunk)
    return bins


def zscore(k, n, base, nall):
    if n == 0:
        return -1e9
    p = k / n
    sd = math.sqrt(max(base * (1 - base), 1e-9) / n)
    return (p - base) / sd


def run(path, subset=None):
    header, rows, gi, feats = build(path)
    data = []
    for i, r in enumerate(rows):
        if subset is not None and i not in subset:
            continue
        if gi >= len(r):
            continue
        g = to_num(r[gi])
        if g is not None:
            data.append((r, g))
    if len(data) < 8:
        print("Not enough rows.")
        print("RESULT " + json.dumps({"factors": []}))
        return
    goals = sorted(g for _, g in data)
    thr = goals[int(len(goals) * 0.75)]
    exp = [g >= thr and g > goals[0] for _, g in data]
    nall = len(data)
    base = sum(exp) / nall
    print("Expensive = bill >= %.6g (top quarter of %d runs)" % (thr, nall))
    cands = []
    for k in feats:
        name = header[k]
        if name and name[-1] == "X":
            continue
        col = []
        for idx, (r, g) in enumerate(data):
            s = r[k].strip() if k < len(r) else "?"
            if s in ("?", ""):
                col.append(None)
                continue
            v = to_num(s)
            col.append(v if v is not None else s)
        present = [c for c in col if c is not None]
        if not present:
            continue
        numeric = all(isinstance(c, float) for c in present)
        best = None
        minn = max(5, int(0.05 * nall))
        if numeric:
            bins = bins_for(present)
            for i in range(len(bins)):
                for j in range(i, len(bins)):
                    if i == 0 and j == len(bins) - 1:
                        continue
                    lo, hi = bins[i][0], bins[j][-1]
                    sel = [idx for idx, c in enumerate(col)
                           if c is not None and lo <= c <= hi]
                    if len(sel) < minn:
                        continue
                    kk = sum(exp[x] for x in sel)
                    z = zscore(kk, len(sel), base, nall)
                    if best is None or z > best[0]:
                        best = (z, lo, hi, len(sel), kk)
            if best:
                z, lo, hi, n, kk = best
                if lo == hi:
                    f = {"column": name, "value": lo}
                else:
                    f = {"column": name, "lo": lo, "hi": hi}
                cands.append((z, f, n, kk))
        else:
            for v in sorted(set(present), key=str):
                sel = [idx for idx, c in enumerate(col) if c == v]
                if len(sel) < minn:
                    continue
                kk = sum(exp[x] for x in sel)
                z = zscore(kk, len(sel), base, nall)
                if best is None or z > best[0]:
                    best = (z, v, v, len(sel), kk)
            if best:
                z, v, _, n, kk = best
                cands.append((z, {"column": name, "value": v}, n, kk))
    cands.sort(key=lambda c: -c[0])
    out = []
    for z, f, n, kk in cands:
        if z <= 2 or len(out) >= 6:
            continue
        out.append(f)
        if "value" in f:
            desc = "%s = %s" % (f["column"], f["value"])
        else:
            desc = "%s in [%s, %s]" % (f["column"], f["lo"], f["hi"])
        print("%s: %d runs, %.0f%% expensive (baseline %.0f%%), score %.1f"
              % (desc, n, 100.0 * kk / n, 100 * base, z))
    if not out:
        print("No knob stands out clearly.")
    print("RESULT " + json.dumps({"factors": out}))


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    subset = None
    if len(sys.argv) > 2:
        subset = set()
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.add(int(p))
                except ValueError:
                    pass
    run(sys.argv[1], subset)


if __name__ == "__main__":
    main()
