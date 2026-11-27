import sys
import json

import numpy as np

from ask1 import load, score_rows, to_float
from ask2 import feature_indices
from ask1 import goal_indices


def find_factors(header, rows, top=6):
    gi, vals, scores = score_rows(header, rows)
    ids = sorted(scores)
    if len(ids) < 8:
        return [], 0, 0
    s = np.array([scores[n] for n in ids])
    cut = np.quantile(s, 0.75)
    bad = np.array([scores[n] >= cut for n in ids])
    base = bad.mean()
    fi = feature_indices(header, gi)
    cands = []
    for i in fi:
        name = header[i]
        raw = [rows[n][i].strip() if i < len(rows[n]) else "?" for n in ids]
        numeric = name[:1].isupper()
        best = None
        if numeric:
            x = np.array([v if v is not None else np.nan
                          for v in (to_float(t) for t in raw)])
            ok = ~np.isnan(x)
            if ok.sum() < 8:
                continue
            u = np.unique(x[ok])
            if len(u) > 10:
                pts = np.unique(np.quantile(x[ok], np.linspace(0, 1, 11)))
            else:
                pts = u
            for a in range(len(pts)):
                for b in range(a, len(pts)):
                    lo, hi = pts[a], pts[b]
                    if a == 0 and b == len(pts) - 1:
                        continue
                    sel = ok & (x >= lo) & (x <= hi)
                    k = sel.sum()
                    if k < 5:
                        continue
                    prec = bad[sel].mean()
                    sc = (prec - base) * np.sqrt(k)
                    if best is None or sc > best[0]:
                        best = (sc, prec, k, lo, hi)
            if best and best[0] > 0:
                sc, prec, k, lo, hi = best
                if lo == hi:
                    f = {"column": name, "value": float(lo)}
                else:
                    f = {"column": name, "lo": float(lo), "hi": float(hi)}
                cands.append((sc, prec, k, f))
        else:
            for v in set(raw):
                if v in ("?", ""):
                    continue
                sel = np.array([t == v for t in raw])
                k = sel.sum()
                if k < 5:
                    continue
                prec = bad[sel].mean()
                sc = (prec - base) * np.sqrt(k)
                if best is None or sc > best[0]:
                    best = (sc, prec, k, v)
            if best and best[0] > 0:
                cands.append((best[0], best[1], best[2],
                              {"column": name, "value": best[3]}))
    cands.sort(key=lambda c: -c[0])
    return cands[:top], base, len(ids)


def main():
    path = sys.argv[1]
    header, rows = load(path)
    cands, base, n = find_factors(header, rows)
    print(f"Bad plans = worst quarter of {n} fully costed plans by combined "
          f"distance on effort, months, defects, risk (base rate {base:.2f}).")
    print("What bad plans have in common (share of plans with this trait that are bad):")
    for sc, prec, k, f in cands:
        if "value" in f:
            d = f"{f['column']} = {f['value']}"
        else:
            d = f"{f['column']} in [{f['lo']:g}, {f['hi']:g}]"
        print(f"  {d}: {prec:.0%} bad among {k} plans")
    print("RESULT " + json.dumps({"factors": [c[3] for c in cands]}))


if __name__ == "__main__":
    main()
