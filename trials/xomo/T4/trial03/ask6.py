import sys
import json

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from ask1 import load, goal_indices, to_float, score_rows
from ask2 import feature_indices, build_features, predict


def row_goals(header, rows, gi, n, guesses):
    g = [to_float(rows[n][i]) if i < len(rows[n]) else None for i in gi]
    if all(v is not None for v in g):
        return g, False
    gu = guesses.get(str(n), {})
    return [gu.get(header[i], 0.0) if v is None else v for v, i in zip(g, gi)], True


def distance(header, gi, g, lo, hi):
    d = 0.0
    for k, i in enumerate(gi):
        span = hi[k] - lo[k]
        z = (g[k] - lo[k]) / span if span > 0 else 0.0
        if header[i].endswith("+"):
            z = 1 - z
        d += z * z
    return float(np.sqrt(d / len(gi)))


def explain(header, rows, a, b):
    gi, vals, scores = score_rows(header, rows)
    lo = [min(v[k] for v in vals.values()) for k in range(len(gi))] if vals else [0] * len(gi)
    hi = [max(v[k] for v in vals.values()) for k in range(len(gi))] if vals else [1] * len(gi)
    guesses = predict(header, rows, [a, b])
    ga, ea = row_goals(header, rows, gi, a, guesses)
    gb, eb = row_goals(header, rows, gi, b, guesses)
    da = distance(header, gi, ga, lo, hi)
    db = distance(header, gi, gb, lo, hi)
    better = "a" if da <= db else "b"
    w, l = (a, b) if better == "a" else (b, a)

    fi = feature_indices(header, gi)
    X = build_features(header, rows, fi)
    train = [n for n in scores if n not in (a, b)]
    reasons = []
    if len(train) >= 5 and fi:
        y = np.array([scores[n] for n in train])
        model = RandomForestRegressor(n_estimators=200, random_state=0)
        model.fit(X[train], y)
        base = float(model.predict(X[w:w + 1])[0])
        eff = []
        for j, i in enumerate(fi):
            if X[w][j] == X[l][j]:
                continue
            xs = X[w].copy()
            xs[j] = X[l][j]
            e = float(model.predict(xs.reshape(1, -1))[0]) - base
            if e > 0:
                eff.append((e, i))
        eff.sort(key=lambda t: -t[0])
        reasons = [i for _, i in eff[:4]]
    if not reasons:
        reasons = [i for j, i in enumerate(fi) if X[w][j] != X[l][j]][:3]

    def val(n, i):
        return rows[n][i].strip() if i < len(rows[n]) else "?"

    out = [{"column": header[i], "a": val(a, i), "b": val(b, i)} for i in reasons]
    return better, out, (ga, ea, da), (gb, eb, db), gi


def main():
    path = sys.argv[1]
    a = int(sys.argv[2])
    b = int(sys.argv[3])
    header, rows = load(path)
    better, reasons, A, B, gi = explain(header, rows, a, b)
    name = {"a": a, "b": b}[better]
    print(f"Recommendation: back plan {better.upper()} (row {name}).")
    for lab, n, (g, est, d) in (("A", a, A), ("B", b, B)):
        s = ", ".join(f"{header[i]}={g[k]:g}" for k, i in enumerate(gi))
        print(f"Plan {lab} (row {n}){' [estimated goals]' if est else ''}: {s}; "
              f"distance to ideal={d:.4f} (lower is better)")
    print("Reasons (plan settings where the chosen plan's value predicts a better outcome):")
    for r in reasons:
        print(f"  {r['column']}: A={r['a']}, B={r['b']}")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
