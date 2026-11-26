import sys, json
import numpy as np
from ask1 import load, goal_indices
from ask2 import feature_columns, to_float
from ask4 import goal_vals, scores_of

BAD_FRAC = 0.25


def best_for_column(vals, bad, numeric):
    nb = bad.sum()
    nr = len(bad) - nb
    best = None
    if nb == 0 or nr == 0:
        return None

    def evaluate(mask, desc):
        nonlocal best
        if mask.sum() < 3:
            return
        d = mask[bad].sum() / nb - mask[~bad].sum() / nr
        if best is None or d > best[0]:
            best = (d, desc, mask.sum())

    if numeric:
        arr = np.array([np.nan if v is None else v for v in vals], dtype=float)
        u = np.unique(arr[~np.isnan(arr)])
        if len(u) > 20:
            u = np.unique(np.quantile(arr[~np.isnan(arr)], np.linspace(0, 1, 21)))
        for i in range(len(u)):
            for j in range(i, len(u)):
                if i == 0 and j == len(u) - 1:
                    continue
                m = (arr >= u[i]) & (arr <= u[j])
                if u[i] == u[j]:
                    desc = {"value": float(u[i])}
                else:
                    desc = {"lo": float(u[i]), "hi": float(u[j])}
                evaluate(m, desc)
    else:
        arr = np.array(vals, dtype=object)
        for c in set(vals):
            if c == "?":
                continue
            evaluate(arr == c, {"value": c})
    return best


def analyse(path):
    header, rows = load(path)
    gi = goal_indices(header)
    cols = feature_columns(header, gi)
    idx = []
    G = []
    for n, r in enumerate(rows):
        g = goal_vals(r, gi)
        if g is not None:
            idx.append(n)
            G.append(g)
    if len(idx) < 8:
        return header, []
    s = scores_of(G)
    thr = np.quantile(s, 1 - BAD_FRAC)
    bad = s >= thr
    results = []
    for i in cols:
        raw = [(rows[n][i].strip() if i < len(rows[n]) else "?") for n in idx]
        numeric = header[i][0].isupper()
        if numeric:
            vals = [to_float(x) if x != "?" else None for x in raw]
            if sum(v is not None for v in vals) < len(vals) // 2:
                continue
        else:
            vals = raw
        b = best_for_column(vals, bad, numeric)
        if b is None or b[0] <= 0:
            continue
        d, desc, cnt = b
        entry = {"column": header[i]}
        entry.update(desc)
        results.append((d, entry, cnt))
    results.sort(key=lambda x: -x[0])
    return header, results[:6]


def main():
    path = sys.argv[1]
    header, res = analyse(path)
    print("Bad plans = worst quarter by combined normalised EFFORT-, MONTHS-, DEFECTS-, RISKS-.")
    print("Factors that best separate bad plans from the rest (most important first):")
    for d, e, c in res:
        e2 = {k: v for k, v in e.items() if k != "column"}
        print(f"  {e['column']} {e2}: matches {c} plans, separation={d:.2f}")
    print("RESULT " + json.dumps({"factors": [e for _, e, _ in res]}))


if __name__ == "__main__":
    main()
