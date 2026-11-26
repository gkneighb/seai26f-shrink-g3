import sys
import json
import itertools

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load
from ask2 import GOAL, is_ignored
from ask4 import parse, impute


def candidates(col, cur, maxn=15):
    v = col[~np.isnan(col)]
    u = np.unique(v)
    if len(u) > maxn:
        u = np.unique(np.quantile(v, np.linspace(0, 1, maxn)))
    return [float(x) for x in u if x != cur]


def fmt(x):
    return int(x) if float(x).is_integer() else float(x)


def analyse(header, rows, t):
    goal = header.index(GOAL)
    feat = [j for j, h in enumerate(header) if j != goal and not is_ignored(h)]
    X, y = parse(header, rows)
    known = [i for i in range(len(rows)) if y[i] is not None]
    med_goal = float(np.median([y[i] for i in known]))
    train = [i for i in known if i != t]
    Xt = X[train]
    med = np.nanmedian(Xt, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    model = RandomForestRegressor(n_estimators=150, random_state=0, n_jobs=1)
    model.fit(impute(Xt, med), np.array([y[i] for i in train]))
    x0 = impute(X[t:t + 1], med)[0]
    p0 = float(model.predict(x0.reshape(1, -1))[0])
    actual = y[t]
    rng = np.nanmax(X, axis=0) - np.nanmin(X, axis=0)
    rng = np.where(np.isnan(rng) | (rng == 0), 1.0, rng)
    cands = {}
    for k in range(len(feat)):
        cands[k] = candidates(X[:, k], x0[k])
    cur = actual if actual is not None else p0
    info = {"median": med_goal, "pred": p0, "actual": actual}
    if cur <= med_goal:
        return {}, info, feat
    target = med_goal
    for size in (1, 2, 3):
        best = None
        cols = [k for k in cands if cands[k]]
        if size == 3:
            cols = sorted(cols, key=lambda k: 0)[:len(cols)]
        for combo in itertools.combinations(cols, size):
            lists = [cands[k] for k in combo]
            if size == 3:
                lists = [l[::2] or l for l in lists]
            grid = list(itertools.product(*lists))
            M = np.tile(x0, (len(grid), 1))
            for gi, k in enumerate(combo):
                M[:, k] = [g[gi] for g in grid]
            p = model.predict(M)
            for gi_, g in enumerate(grid):
                if p[gi_] < target:
                    cost = sum(abs(g[i] - x0[k]) / rng[k] for i, k in enumerate(combo))
                    if best is None or cost < best[0]:
                        best = (cost, combo, g, float(p[gi_]))
        if best is not None:
            _, combo, g, pp = best
            info["new_pred"] = pp
            return {header[feat[k]]: fmt(g[i]) for i, k in enumerate(combo)}, info, feat
    return {}, info, feat


def main():
    header, rows = load(sys.argv[1])
    t = int(sys.argv[2])
    changes, info, feat = analyse(header, rows, t)
    print("Row %d: recorded bill %s, model estimate %.4f, typical (median) bill %.4f"
          % (t, info["actual"], info["pred"], info["median"]))
    if changes:
        print("Smallest knob change predicted to bring the bill under typical:")
        for c, v in changes.items():
            print("%s -> %s" % (c, v))
        print("Estimated bill after change: %.4f" % info["new_pred"])
    elif (info["actual"] if info["actual"] is not None else info["pred"]) <= info["median"]:
        print("This config is already at or under the typical bill; no change needed.")
    else:
        print("No small change found that gets it under the typical bill.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
