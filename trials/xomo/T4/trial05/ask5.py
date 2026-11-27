import sys, json
import numpy as np
from ask1 import load
from ask2 import tofloat
from ask4 import scores_of


def analyse(path):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("-")]
    Y, idx = [], []
    for k, r in enumerate(rows):
        y = [tofloat(r[i]) if i < len(r) else None for i in goals]
        if all(v is not None for v in y):
            Y.append(y)
            idx.append(k)
    if len(idx) < 4:
        return header, [], 0, 0
    s = scores_of(Y)
    thr = np.percentile(s, 75)
    bad = s >= thr
    base = bad.mean()
    n = len(idx)
    cands = []
    for c, h in enumerate(header):
        if h.endswith("X") or h.endswith("-") or h.endswith("+"):
            continue
        vals = [rows[k][c] if c < len(rows[k]) else "?" for k in idx]
        nums = [tofloat(v) if v != "?" else None for v in vals]
        isnum = h[0].isupper() and sum(v is not None for v in nums) >= 0.8 * len([v for v in vals if v != "?"]) and any(v is not None for v in nums)
        best = None
        if isnum:
            ok = np.array([v is not None for v in nums])
            arr = np.array([v if v is not None else np.nan for v in nums])
            u = np.unique(arr[ok])
            if len(u) > 12:
                t = np.unique(np.quantile(arr[ok], np.linspace(0, 1, 11)))
            else:
                t = u
            for i in range(len(t)):
                for j in range(i, len(t)):
                    if i == 0 and j == len(t) - 1:
                        continue
                    m = ok & (arr >= t[i]) & (arr <= t[j])
                    ni = int(m.sum())
                    if ni < max(5, 0.05 * n):
                        continue
                    p = bad[m].mean()
                    sc = (p - base) * np.sqrt(ni)
                    if best is None or sc > best[0]:
                        best = (sc, {"column": h, "lo": float(t[i]), "hi": float(t[j])}, p, ni)
        else:
            for v in set(vals):
                if v == "?":
                    continue
                m = np.array([x == v for x in vals])
                ni = int(m.sum())
                if ni < max(5, 0.05 * n) or ni == n:
                    continue
                p = bad[m].mean()
                sc = (p - base) * np.sqrt(ni)
                if best is None or sc > best[0]:
                    best = (sc, {"column": h, "value": v}, p, ni)
        if best and best[0] > 0:
            cands.append(best)
    cands.sort(key=lambda x: -x[0])
    return header, cands[:6], base, n


def main():
    path = sys.argv[1]
    header, top, base, n = analyse(path)
    print("Bad plans = worst quarter of %d costed plans by combined distance across "
          "effort, months, defects and risk (base rate %.2f)." % (n, base))
    print("Conditions most over-represented among bad plans:")
    factors = []
    for sc, f, p, ni in top:
        if "value" in f:
            d = "%s = %s" % (f["column"], f["value"])
        else:
            d = "%s in [%g, %g]" % (f["column"], f["lo"], f["hi"])
        print("  %s: %.0f%% of %d such plans are bad (vs %.0f%% overall)" % (d, 100 * p, ni, 100 * base))
        factors.append(f)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
