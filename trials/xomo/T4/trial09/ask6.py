import sys
import json
import numpy as np
from ask1 import load
from ask2 import build_features, to_float, is_missing
from ask4 import goal_matrix, scores_for


def analyze(path, a, b):
    from sklearn.ensemble import RandomForestRegressor
    header, rows = load(path)
    goals = []
    for i, h in enumerate(header):
        if h.endswith("-") or h.endswith("+"):
            goals.append((i, -1 if h.endswith("-") else 1))
    gset = {i for i, _ in goals}
    feat_idx = [i for i, h in enumerate(header)
                if i not in gset and not h.endswith("X")]
    vals = goal_matrix(header, rows, goals)
    complete = [k for k, v in enumerate(vals) if all(x is not None for x in v)]

    X = build_features(header, rows, feat_idx)
    # fill missing goals of the two rows with model guesses
    filled = {}
    for k in (a, b):
        v = list(vals[k])
        for j, (gi, _) in enumerate(goals):
            if v[j] is None:
                tr = [t for t in complete]
                y = np.array([vals[t][j] for t in tr])
                m = RandomForestRegressor(n_estimators=100, random_state=1)
                m.fit(X[tr], y)
                v[j] = float(m.predict(X[[k]])[0])
        filled[k] = v
    allv = [vals[k] for k in complete] + [filled[a], filled[b]]
    sc = scores_for(allv, goals, list(range(len(allv))))
    sa, sb = float(sc[-2]), float(sc[-1])
    better, worse = (a, b) if sa <= sb else (b, a)
    label = "a" if better == a else "b"

    print(f"Plan A = row {a}, plan B = row {b}")
    for j, (gi, d) in enumerate(goals):
        print(f"  {header[gi]}: A={filled[a][j]:.4g}  B={filled[b][j]:.4g} (lower is better)"
              if d == -1 else
              f"  {header[gi]}: A={filled[a][j]:.4g}  B={filled[b][j]:.4g} (higher is better)")
    print(f"Combined normalised distance to ideal (0 best): A={sa:.3f}, B={sb:.3f}")
    print(f"Verdict: plan {label.upper()} (row {better}) is the better plan.")

    # which differing inputs explain the advantage
    diff = []
    for i in feat_idx:
        va = rows[better][i] if i < len(rows[better]) else "?"
        vb = rows[worse][i] if i < len(rows[worse]) else "?"
        if va != vb:
            diff.append(i)
    y = scores_for(vals, goals, complete)
    model = RandomForestRegressor(n_estimators=200, random_state=1)
    model.fit(X[complete], y)
    base = float(model.predict(X[[better]])[0])
    effects = []
    for i in diff:
        mod = [list(r) for r in rows]
        r = list(rows[better])
        while len(r) <= i:
            r.append("?")
        r[i] = rows[worse][i] if i < len(rows[worse]) else "?"
        mod.append(r)
        Xm = build_features(header, mod, feat_idx)
        p = float(model.predict(Xm[[len(mod) - 1]])[0])
        effects.append((p - base, i))
    effects.sort(key=lambda t: -t[0])
    chosen = [e for e in effects if e[0] > 0][:5]
    if not chosen:
        chosen = effects[:3]

    print("Reasons (inputs where the better plan's setting predicts a better outcome "
          "than the other plan's setting):")
    reasons = []
    for eff, i in chosen:
        va = rows[a][i] if i < len(rows[a]) else "?"
        vb = rows[b][i] if i < len(rows[b]) else "?"
        reasons.append({"column": header[i], "a": va, "b": vb})
        print(f"  {header[i]}: A has {va}, B has {vb}; giving the better plan the other "
              f"plan's value would worsen its predicted score by {eff:.3f}")
    print("RESULT " + json.dumps({"better": label, "reasons": reasons}))


if __name__ == "__main__":
    a = int(sys.argv[2])
    b = int(sys.argv[3])
    analyze(sys.argv[1], a, b)
