import sys
import json

import numpy as np

from ask1 import load, to_num
from ask2 import guess
from ask4 import goal_cols, scores


def analyse(path, a, b):
    header, data = load(path)
    goals = goal_cols(header)
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X")]
    costed, G = [], []
    for n, r in enumerate(data):
        vals = [to_num(r[i]) if i < len(r) else None for i in goals]
        if all(v is not None for v in vals):
            costed.append(n)
            G.append(vals)
    gv = {}
    for n in (a, b):
        vals = [to_num(data[n][i]) if i < len(data[n]) else None for i in goals]
        if all(v is not None for v in vals):
            gv[n] = vals
    missing = [n for n in (a, b) if n not in gv]
    if missing:
        _, _, out = guess(path, set(missing))
        for n in missing:
            g = out.get(str(n))
            gv[n] = [g[header[i]] for i in goals] if g else [0.0] * len(goals)
    allG = np.array(G + [gv[a], gv[b]], float)
    s = scores(header, goals, allG)
    sa, sb = float(s[-2]), float(s[-1])
    winner = a if sa <= sb else b
    loser = b if winner == a else a
    sc = s[:-2]
    sstd = float(sc.std()) if len(sc) > 1 and sc.std() > 0 else 1.0

    def raw(n, i):
        return data[n][i].strip() if i < len(data[n]) else "?"

    reasons = []
    for i in feats:
        h = header[i]
        rw, rl = raw(winner, i), raw(loser, i)
        if rw == rl or rw in ("?", "") or rl in ("?", ""):
            continue
        if h[:1].isupper():
            xs = np.array([to_num(raw(n, i)) if to_num(raw(n, i)) is not None else np.nan
                           for n in costed], float)
            ok = ~np.isnan(xs)
            xw, xl = to_num(rw), to_num(rl)
            if ok.sum() < 3 or xw is None or xl is None:
                continue
            x = xs[ok]
            y = sc[ok]
            if x.var() == 0:
                continue
            slope = np.cov(x, y, bias=True)[0, 1] / x.var()
            eff = slope * (xw - xl) / sstd
        else:
            def m(v):
                ys = [sc[k] for k, n in enumerate(costed) if raw(n, i) == v]
                return (np.mean(ys), len(ys)) if ys else (None, 0)
            mw, cw = m(rw)
            ml, cl = m(rl)
            if mw is None or ml is None or cw < 2 or cl < 2:
                continue
            eff = (mw - ml) / sstd
        if eff < 0:
            reasons.append((eff, h, rw, rl))
    reasons.sort()
    return header, goals, gv, sa, sb, winner, loser, reasons[:5]


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2].strip(",[]")), int(sys.argv[3].strip(",[]"))
    header, goals, gv, sa, sb, w, l, reasons = analyse(path, a, b)
    name = {a: "a", b: "b"}
    print(f"Plan {name[w]} (row {w}) is better than plan {name[l]} (row {l}).")
    print(f"Combined distance to ideal (lower is better): row {a}={sa:.4f}, row {b}={sb:.4f}")
    for k, i in enumerate(goals):
        print(f"  {header[i]}: row {a}={gv[a][k]:g}, row {b}={gv[b][k]:g}")
    print("Reasons (inputs that differ and that, across the historical plans, go with better results):")
    out = []
    for eff, h, rw, rl in reasons:
        va, vb = (rw, rl) if w == a else (rl, rw)
        print(f"  {h}: plan a has {va}, plan b has {vb}; the winner's setting is associated with lower cost/risk")
        out.append({"column": h, "a": va, "b": vb})
    print("RESULT " + json.dumps({"better": name[w], "reasons": out}))


if __name__ == "__main__":
    main()
