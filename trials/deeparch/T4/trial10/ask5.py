import sys
import json

import numpy as np

from ask1 import load
from ask2 import to_float, GOAL


def num(v):
    return int(v) if float(v).is_integer() else float(v)


def tstat(y, mask):
    a = y[mask]
    b = y[~mask]
    if len(a) < 5 or len(b) < 5:
        return 0.0
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    if se == 0:
        return 0.0
    return float((a.mean() - b.mean()) / se)


def analyse(header, rows):
    g = header.index(GOAL)
    idx = [i for i, r in enumerate(rows) if len(r) > g and to_float(r[g]) is not None]
    y = np.array([to_float(rows[i][g]) for i in idx])
    results = []
    for j, h in enumerate(header):
        if j == g or h.endswith("X"):
            continue
        raw = [rows[i][j].strip() if j < len(rows[i]) else "?" for i in idx]
        ok = np.array([v not in ("?", "") for v in raw])
        known = [v for v in raw if v not in ("?", "")]
        if not known:
            continue
        isnum = all(to_float(v) is not None for v in known)
        best = None
        if isnum:
            x = np.array([to_float(v) if to_float(v) is not None else np.nan for v in raw])
            u = np.unique(x[ok])
            if len(u) < 2:
                continue
            cands = []
            if len(u) <= 12:
                for v in u:
                    cands.append((v, v))
            ths = u if len(u) <= 40 else np.unique(np.quantile(x[ok], np.linspace(0.05, 0.95, 19)))
            for t in ths:
                cands.append((u[0], t))
                cands.append((t, u[-1]))
            for lo, hi in cands:
                if lo == u[0] and hi == u[-1]:
                    continue
                m = ok & (x >= lo) & (x <= hi)
                s = tstat(y, m)
                if best is None or s > best[0]:
                    best = (s, lo, hi, m)
            if best and best[0] > 0:
                s, lo, hi, m = best
                if lo == hi:
                    f = {"column": h, "value": num(lo)}
                else:
                    f = {"column": h, "lo": num(lo), "hi": num(hi)}
                results.append((s, f, float(y[m].mean()), int(m.sum())))
        else:
            for v in sorted(set(known)):
                m = np.array([r == v for r in raw])
                s = tstat(y, m)
                if best is None or s > best[0]:
                    best = (s, v, m)
            if best and best[0] > 0:
                s, v, m = best
                results.append((s, {"column": h, "value": v}, float(y[m].mean()), int(m.sum())))
    results.sort(key=lambda t: -t[0])
    return results, float(y.mean()), float(np.percentile(y, 75))


def main():
    header, rows = load(sys.argv[1])
    results, mean, q75 = analyse(header, rows)
    print(f"Overall mean bill {mean:.4f}; expensive runs are those above {q75:.4f}.")
    print("Settings most associated with a high bill:")
    chosen = []
    for s, f, m, n in results:
        if s < 3 and chosen:
            break
        if len(chosen) >= 6:
            break
        chosen.append(f)
        print(f"  {f}: n={n}, mean bill {m:.4f}, t={s:.2f}")
    print("RESULT " + json.dumps({"factors": chosen}))


if __name__ == "__main__":
    main()
