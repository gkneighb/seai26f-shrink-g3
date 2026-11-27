import sys
import json

import numpy as np

from ask1 import load, to_num
from ask4 import goal_cols, scores


def analyse(path, subset=None):
    header, data = load(path)
    goals = goal_cols(header)
    rows = []
    G = []
    for n, r in enumerate(data):
        if subset is not None and n not in subset:
            continue
        vals = [to_num(r[i]) if i < len(r) else None for i in goals]
        if goals and all(v is not None for v in vals):
            rows.append(n)
            G.append(vals)
    if len(rows) < 4:
        return header, [], 0, 0
    s = scores(header, goals, G)
    thr = np.quantile(s, 0.75)
    bad = s >= thr
    B = int(bad.sum())
    R = len(rows) - B
    if B == 0 or R == 0:
        return header, [], B, R
    cands = []
    for i, h in enumerate(header):
        if i in goals or h.endswith("X"):
            continue
        raw = [data[n][i].strip() if i < len(data[n]) else "?" for n in rows]
        if h[:1].isupper():
            vals = np.array([np.nan if v in ("?", "") else (to_num(v) if to_num(v) is not None else np.nan)
                             for v in raw], float)
            known = vals[~np.isnan(vals)]
            if len(known) == 0:
                continue
            uniq = np.unique(known)
            if len(uniq) > 12:
                cuts = np.unique(np.quantile(known, np.linspace(0, 1, 13)))
            else:
                cuts = uniq
            for a in range(len(cuts)):
                for b in range(a, len(cuts)):
                    lo, hi = cuts[a], cuts[b]
                    if len(uniq) > 12 and b == len(cuts) - 1 and a == 0:
                        continue
                    if len(uniq) <= 12 and a == 0 and b == len(cuts) - 1:
                        continue
                    m = (vals >= lo) & (vals <= hi)
                    cands.append((h, {"column": h, "lo": float(lo), "hi": float(hi)}, m))
        else:
            arr = np.array(raw)
            for v in sorted(set(raw) - {"?", ""}):
                cands.append((h, {"column": h, "value": v}, arr == v))
    best = {}
    for h, spec, m in cands:
        a = int((m & bad).sum())
        b = int((m & ~bad).sum())
        pb = a / B
        pr = b / R
        if pb <= pr or a == 0:
            continue
        sc = pb * pb / (pb + pr)
        if h not in best or sc > best[h][0]:
            best[h] = (sc, spec, pb, pr)
    ranked = sorted(best.values(), key=lambda t: -t[0])[:6]
    return header, ranked, B, R


def main():
    path = sys.argv[1]
    subset = None
    if len(sys.argv) > 2:
        try:
            subset = set(int(a.strip(",[]")) for a in sys.argv[2:] if a.strip(",[]"))
        except ValueError:
            subset = None
    header, ranked, B, R = analyse(path, subset)
    print(f"Bad plans = worst quarter on combined effort, months, defects, risk ({B} bad vs {R} others).")
    print("Conditions most over-represented among the bad plans:")
    factors = []
    for sc, spec, pb, pr in ranked:
        if "value" in spec:
            d = f"{spec['column']} = {spec['value']}"
        else:
            d = f"{spec['column']} in [{spec['lo']:g}, {spec['hi']:g}]"
        print(f"  {d}: in {pb:.0%} of bad plans vs {pr:.0%} of others")
        factors.append(spec)
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
