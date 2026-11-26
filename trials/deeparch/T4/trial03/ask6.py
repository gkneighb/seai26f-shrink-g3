import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load, find_goal, parse
from ask2 import goal_indices, feature_indices, build_features


def analyse(path, a, b):
    header, rows = load(path)
    gi = find_goal(header)
    goals = goal_indices(header)
    fidx = feature_indices(header, goals)
    X = build_features(rows, fidx)
    known = dict(parse(rows, gi))
    train = [(i, v) for i, v in known.items() if i not in (a, b)] or list(known.items())
    idx = [i for i, _ in train]
    y = np.array([v for _, v in train])
    model = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=1)
    model.fit(X[idx], y)

    def f(x):
        return float(model.predict(np.asarray(x).reshape(1, -1))[0])

    pa, pb = f(X[a]), f(X[b])
    va = known.get(a, pa)
    vb = known.get(b, pb)
    better = "a" if va <= vb else "b"
    w, l = (a, b) if better == "a" else (b, a)
    # attribute using model predictions
    fw, fl = f(X[w]), f(X[l])
    effects = []
    for j, c in enumerate(fidx):
        rw, rl = rows[w][c].strip(), rows[l][c].strip()
        if rw == rl:
            continue
        xl = X[l].copy()
        xl[j] = X[w][j]
        xw = X[w].copy()
        xw[j] = X[l][j]
        d = 0.5 * ((f(xl) - fl) + (fw - f(xw)))
        effects.append((d, c))
    effects.sort()
    neg = [e for e in effects if e[0] < 0]
    chosen = []
    total = sum(-d for d, _ in neg)
    cum = 0.0
    for d, c in neg:
        chosen.append((d, c))
        cum += -d
        if len(chosen) >= 5 or cum >= 0.8 * total:
            break
    if not chosen and effects:
        chosen = effects[:1]

    name = header[gi]
    src = "recorded" if (a in known and b in known) else "predicted"
    print(f"Comparing row {a} vs row {b} on {name} (lower is better).")
    print(f"Row {a}: {src} bill {va:.4f}; row {b}: {src} bill {vb:.4f}.")
    print(f"Launch row {a if better == 'a' else b}: it is expected to cost "
          f"{abs(va - vb):.4f} less.")
    print("Settings that explain the difference:")
    reasons = []
    for d, c in chosen:
        print(f"  {header[c]}: row {a}={rows[a][c]}, row {b}={rows[b][c]} "
              f"(est. saving {-d:.4f})")
        reasons.append({"column": header[c], "a": rows[a][c], "b": rows[b][c]})
    return {"better": better, "reasons": reasons}


def main():
    a, b = int(sys.argv[2]), int(sys.argv[3])
    out = analyse(sys.argv[1], a, b)
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
