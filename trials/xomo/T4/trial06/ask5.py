import sys
import json

import numpy as np

from ask1 import load, to_num
from ask2 import build
from ask4 import score_all


def analyse(path):
    header, rows, goals, feats = build(path)
    signs = [1 if header[i].endswith("+") else -1 for i in goals]
    ok = []
    for n, r in enumerate(rows):
        g = [to_num(r[i]) if i < len(r) else None for i in goals]
        if all(v is not None for v in g):
            ok.append((n, g))
    if not ok:
        return header, [], 0, 0.0
    G = np.array([g for _, g in ok], float)
    s = score_all(G, signs)
    cut = np.quantile(s, 0.75)
    bad = s >= cut
    base = bad.mean()
    ridx = [n for n, _ in ok]
    cols = list(feats)
    for i, h in enumerate(header):
        if i not in cols and i not in goals and h and h[0].islower() and not h.endswith("X"):
            cols.append(i)
    minsup = max(3, int(0.08 * len(ok)))
    results = []
    for i in cols:
        h = header[i]
        raw = [rows[n][i].strip() if i < len(rows[n]) else "?" for n in ridx]
        if h[0].isupper():
            vals = [to_num(x) for x in raw]
            valid = np.array([v is not None for v in vals])
            arr = np.array([v if v is not None else np.nan for v in vals], float)
            u = np.unique(arr[valid])
            if len(u) == 0:
                continue
            if len(u) > 30:
                u = np.unique(np.quantile(arr[valid], np.linspace(0, 1, 13)))
            best = None
            for a in range(len(u)):
                for b in range(a, len(u)):
                    if a == 0 and b == len(u) - 1:
                        continue
                    m = valid & (arr >= u[a]) & (arr <= u[b])
                    c = int(m.sum())
                    if c < minsup:
                        continue
                    prec = bad[m].mean()
                    sc = (prec - base) * np.sqrt(c)
                    if best is None or sc > best[0]:
                        best = (sc, u[a], u[b], prec, c)
            if best and best[0] > 0:
                _, lo, hi, prec, c = best
                if lo == hi:
                    d = {"column": h, "value": float(lo)}
                else:
                    d = {"column": h, "lo": float(lo), "hi": float(hi)}
                results.append((best[0], d, prec, c))
        else:
            best = None
            for v in set(raw):
                if v == "?":
                    continue
                m = np.array([x == v for x in raw])
                c = int(m.sum())
                if c < minsup:
                    continue
                prec = bad[m].mean()
                sc = (prec - base) * np.sqrt(c)
                if best is None or sc > best[0]:
                    best = (sc, v, prec, c)
            if best and best[0] > 0:
                results.append((best[0], {"column": h, "value": best[1]}, best[2], best[3]))
    results.sort(key=lambda x: -x[0])
    return header, results[:6], len(ok), base


def main():
    path = sys.argv[1]
    header, top, n, base = analyse(path)
    print(f"'Bad' plans = worst quarter of {n} costed plans on combined effort, months, defects, risk.")
    print(f"Base rate of bad plans: {base:.2f}")
    print("Conditions most associated with bad outcomes:")
    for sc, d, prec, c in top:
        if "value" in d:
            desc = f"{d['column']} = {d['value']}"
        else:
            desc = f"{d['column']} in [{d['lo']:g}, {d['hi']:g}]"
        print(f"  {desc}: {prec:.0%} of {c} plans with this are bad")
    print("RESULT " + json.dumps({"factors": [d for _, d, _, _ in top]}))


if __name__ == "__main__":
    main()
