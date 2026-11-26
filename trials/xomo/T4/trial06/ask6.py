import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import to_num
from ask2 import build, guess
from ask4 import score_all


def analyse(path, a, b):
    header, rows, goals, feats = build(path)
    signs = [1 if header[i].endswith("+") else -1 for i in goals]

    def gv(r):
        return [to_num(r[i]) if i < len(r) else None for i in goals]

    known = [n for n, r in enumerate(rows) if all(v is not None for v in gv(r))]
    G = [gv(rows[n]) for n in known]
    est = {}
    missing = [n for n in (a, b) if n not in known]
    if missing:
        _, _, out = guess(path)
        for n in missing:
            if n in out:
                est[n] = [out[n][header[i]] for i in goals]
            else:
                est[n] = [float(np.mean([g[k] for g in G])) if G else 0.0 for k in range(len(goals))]
    extra = list(est.keys())
    allG = np.array(G + [est[n] for n in extra], float)
    sc = score_all(allG, signs)
    score = {n: sc[i] for i, n in enumerate(known + extra)}
    sa, sb = score[a], score[b]
    better = "a" if sa <= sb else "b"
    win, lose = (a, b) if better == "a" else (b, a)

    def fvec(r):
        return [to_num(r[i]) if i < len(r) else None for i in feats]

    X = np.array([[np.nan if v is None else v for v in fvec(rows[n])] for n in known], float)
    med = np.nanmedian(X, axis=0) if len(X) else np.zeros(len(feats))
    med = np.where(np.isnan(med), 0, med)
    Xf = np.where(np.isnan(X), med, X)
    y = np.array([score[n] for n in known])
    reasons = []
    if len(Xf) >= 3:
        m = RandomForestRegressor(n_estimators=200, random_state=1, n_jobs=1)
        m.fit(Xf, y)

        def vec(n):
            v = np.array([np.nan if x is None else x for x in fvec(rows[n])], float)
            return np.where(np.isnan(v), med, v)

        vw, vl = vec(win), vec(lose)
        base = m.predict(vw.reshape(1, -1))[0]
        for k, i in enumerate(feats):
            rw = rows[win][i].strip() if i < len(rows[win]) else "?"
            rl = rows[lose][i].strip() if i < len(rows[lose]) else "?"
            if rw == "?" or rl == "?" or vw[k] == vl[k]:
                continue
            t = vw.copy()
            t[k] = vl[k]
            gain = m.predict(t.reshape(1, -1))[0] - base
            if gain > 0:
                reasons.append((gain, header[i], i))
        reasons.sort(key=lambda x: -x[0])
    top = reasons[:5]
    out = []
    for gain, h, i in top:
        va = rows[a][i].strip()
        vb = rows[b][i].strip()
        out.append({"column": h, "a": va, "b": vb, "gain": gain})
    return header, goals, rows, better, sa, sb, out, est


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    header, goals, rows, better, sa, sb, out, est = analyse(path, a, b)
    print(f"Comparing plan A (row {a}) with plan B (row {b}) on combined effort, months, defects and risk")
    print("(score 0 = best on all four, 1 = worst on all):")
    print(f"  A score {sa:.3f}, B score {sb:.3f}")
    for n, nm in ((a, "A"), (b, "B")):
        if n in est:
            print(f"  note: row {n} ({nm}) has no recorded outcomes; they were estimated.")
    for i in goals:
        va = rows[a][i].strip() if i < len(rows[a]) else "?"
        vb = rows[b][i].strip() if i < len(rows[b]) else "?"
        print(f"  {header[i]}: A={va}, B={vb}")
    if better == "a":
        print("Plan A is the better plan.")
    else:
        print("Plan A is NOT the better plan; plan B scores better.")
    name = "A" if better == "a" else "B"
    print(f"Reasons favouring plan {name} (inputs where its setting predicts a better outcome):")
    for r in out:
        print(f"  {r['column']}: A={r['a']}, B={r['b']}")
    if not out:
        print("  no single input difference clearly explains the gap.")
    reasons = [{"column": r["column"], "a": r["a"], "b": r["b"]} for r in out]
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
