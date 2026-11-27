import json
import sys

import numpy as np

from ask1 import load, score_rows, to_float
from ask2 import feature_columns


def analyse(path):
    header, data = load(path)
    gi, vals, scores = score_rows(header, data)
    idx = sorted(scores)
    s = np.array([scores[n] for n in idx])
    thr = np.quantile(s, 0.75)
    bad = np.array([scores[n] >= thr for n in idx])
    base = bad.mean()
    cands = []
    for c in feature_columns(header):
        name = header[c]
        if name == "DATA":
            continue
        raw = [data[n][c].strip() if c < len(data[n]) else "?" for n in idx]
        if name[:1].isupper():
            v = np.array([np.nan if to_float(x) is None else to_float(x) for x in raw])
            ok = ~np.isnan(v)
            if ok.sum() < 10:
                continue
            u = np.unique(v[ok])
            if len(u) > 12:
                u = np.unique(np.quantile(v[ok], np.linspace(0, 1, 13)))
            best = None
            for a in range(len(u)):
                for b in range(a, len(u)):
                    if a == 0 and b == len(u) - 1:
                        continue
                    m = ok & (v >= u[a]) & (v <= u[b])
                    k = m.sum()
                    if k < max(5, 0.05 * len(idx)):
                        continue
                    p = bad[m].mean()
                    sc = (p - base) * np.sqrt(k)
                    if p > base and (best is None or sc > best[0]):
                        best = (sc, {"column": name, "lo": float(u[a]), "hi": float(u[b])}, p, k)
            if best:
                cands.append(best)
        else:
            r = np.array(raw)
            for val in sorted(set(raw) - {"?", ""}):
                m = r == val
                k = m.sum()
                if k < max(5, 0.05 * len(idx)):
                    continue
                p = bad[m].mean()
                sc = (p - base) * np.sqrt(k)
                if p > base:
                    cands.append((sc, {"column": name, "value": val}, p, k))
    # one per column
    bycol = {}
    for c in cands:
        col = c[1]["column"]
        if col not in bycol or c[0] > bycol[col][0]:
            bycol[col] = c
    top = sorted(bycol.values(), key=lambda c: -c[0])[:6]
    return base, len(idx), top


def main():
    base, n, top = analyse(sys.argv[1])
    print(f"Bad plans = worst quarter by combined normalised distance of EFFORT-, MONTHS-, "
          f"DEFECTS-, RISKS- ({n} scored plans; base rate {base:.2f}).")
    print("Conditions most over-represented among bad plans:")
    for sc, f, p, k in top:
        if "value" in f:
            d = f"{f['column']} = {f['value']}"
        else:
            d = f"{f['column']} in [{f['lo']:g}, {f['hi']:g}]"
        print(f"  {d}: {p:.0%} of {k} matching plans are bad")
    print("RESULT " + json.dumps({"factors": [f for _, f, _, _ in top]}))


if __name__ == "__main__":
    main()
