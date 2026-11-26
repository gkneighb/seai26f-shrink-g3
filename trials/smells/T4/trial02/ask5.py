import json
import sys

import numpy as np

from ask2 import build


def best_split(x, y):
    vals = np.unique(x)
    if len(vals) < 2:
        return None
    if len(vals) > 60:
        cands = np.unique(np.quantile(x, np.linspace(0.02, 0.98, 49)))
    else:
        cands = vals[:-1]
    n = len(y)
    base = y.mean()
    best = None
    for t in cands:
        left = x <= t
        nl, nr = left.sum(), (~left).sum()
        if nl < 3 or nr < 3:
            continue
        pl, pr = y[left].mean(), y[~left].mean()
        gain = base * (1 - base) - (nl / n * pl * (1 - pl) + nr / n * pr * (1 - pr))
        if best is None or gain > best[0]:
            best = (gain, t, pl, pr)
    return best


def analyse(path):
    from sklearn.ensemble import RandomForestClassifier
    header, goal_idx, X, G = build(path)
    feat = [h for i, h in enumerate(header)
            if i not in goal_idx and h[:1].isupper() and not h.endswith("X")]
    known = ~np.all(np.isnan(G), axis=1)
    y = (np.nansum(G, axis=1) > 0).astype(int)[known]
    Xk = X[known]
    if len(y) == 0 or len(set(y)) < 2:
        print("Not enough variation in smells to explain.")
        return []
    rf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1,
                                class_weight="balanced", min_samples_leaf=2)
    rf.fit(Xk, y)
    order = np.argsort(-rf.feature_importances_)
    print(f"{int(y.sum())} of {len(y)} methods are smelly (long method or feature envy).")
    print("Most discriminating metrics:")
    factors = []
    for j in order:
        if len(factors) >= 6:
            break
        x = Xk[:, j]
        uniq = np.unique(x)
        if len(uniq) < 2:
            continue
        name = feat[j]
        if len(uniq) <= 2:
            rates = {float(u): y[x == u].mean() for u in uniq}
            v = max(rates, key=rates.get)
            factors.append({"column": name, "value": v})
            print(f"  {name} = {v:g}: smelly rate {rates[v]:.2f} "
                  f"(overall {y.mean():.2f})")
            continue
        b = best_split(x, y)
        if b is None:
            continue
        gain, t, pl, pr = b
        if pr >= pl:
            lo = float(uniq[uniq > t].min())
            hi = float(uniq.max())
            rate = pr
        else:
            lo = float(uniq.min())
            hi = float(t)
            rate = pl
        factors.append({"column": name, "lo": lo, "hi": hi})
        print(f"  {name} in [{lo:g}, {hi:g}]: smelly rate {rate:.2f} "
              f"(overall {y.mean():.2f})")
    return factors


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    factors = analyse(sys.argv[1])
    print("RESULT " + json.dumps({"factors": factors}))


if __name__ == "__main__":
    main()
