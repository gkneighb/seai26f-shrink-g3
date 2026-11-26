import sys
import json

from ask1 import load, to_float
from ask2 import build, guess


def scores(path, header, rows, goals, G, targets):
    guesses, _, _ = guess(path)
    out = {}
    for k in targets:
        if k in guesses:
            out[k] = sum(guesses[k].values()), "estimated"
        else:
            vals = [v for v in G[k] if v == v]
            out[k] = float(sum(vals)), "labelled"
    return out


def explain(path, a, b):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier

    header, rows = load(path)
    goals, X, G, train, test = build(header, rows)
    numeric = [i for i, h in enumerate(header)
               if h[:1].isupper() and i not in goals and not h.endswith("X")]

    sc = scores(path, header, rows, goals, G, [a, b])
    better = "a" if sc[a][0] >= sc[b][0] else "b"

    idx = train if train else list(range(len(rows)))
    y = (np.nan_to_num(G[idx], nan=0.0) > 0.5).any(axis=1).astype(int)
    if y.min() != y.max():
        clf = RandomForestClassifier(n_estimators=200, random_state=0,
                                     class_weight="balanced", n_jobs=-1)
        clf.fit(X[idx], y)
        imp = clf.feature_importances_
    else:
        imp = np.ones(len(numeric))
    sd = X[idx].std(axis=0)
    sd[sd == 0] = 1.0

    def cell(r, i):
        return r[i] if i < len(r) else "?"

    cand = []
    for j, c in enumerate(numeric):
        va, vb = X[a, j], X[b, j]
        if va == vb:
            continue
        cand.append((imp[j] * abs(va - vb) / sd[j], j, c))
    cand.sort(key=lambda t: -t[0])
    reasons = []
    for _, j, c in cand[:5]:
        reasons.append({"column": header[c], "a": cell(rows[a], c),
                        "b": cell(rows[b], c)})
    return better, reasons, sc


def main():
    path = sys.argv[1]
    a, b = int(sys.argv[2]), int(sys.argv[3])
    better, reasons, sc = explain(path, a, b)
    win, lose = (a, b) if better == "a" else (b, a)
    print(f"Row a={a}: smell score {sc[a][0]:.2f} ({sc[a][1]}); "
          f"row b={b}: smell score {sc[b][0]:.2f} ({sc[b][1]}).")
    print(f"Row {win} is the stronger smell candidate (Is_LM+ / Is_FE+ are to be maximised), "
          f"so it is the one flagged over row {lose}.")
    print("What differs most, and what the author can act on:")
    for r in reasons:
        print(f"  {r['column']}: row {a} = {r['a']}, row {b} = {r['b']}")
    print("Reducing size, branching, nesting and reliance on other classes' data "
          "in the flagged method (e.g. extract smaller methods, move code to the class "
          "whose data it uses) lowers its chance of being flagged.")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main()
