import sys
import json

import numpy as np

from ask1 import load
from ask2 import goal_value, build_features, GOAL


def column_blocks(header, rows, gi):
    cols = [j for j, h in enumerate(header)
            if j != gi and not h.endswith("X") and not h.endswith("+") and not h.endswith("-")]
    blocks = {}
    for j in cols:
        sub = [[(r[j] if j < len(r) else "?")] for r in rows]
        blocks[j] = build_features([header[j]], sub, -1)
    return cols, blocks


def explain(path, a, b):
    from sklearn.ensemble import RandomForestRegressor

    header, rows = load(path)
    gi = header.index(GOAL)
    n = len(rows)
    if not (0 <= a < n and 0 <= b < n):
        print("Row number out of range.")
        print("RESULT " + json.dumps({"better": "a", "reasons": []}))
        return

    ya, yb = goal_value(rows[a], gi), goal_value(rows[b], gi)
    cols, blocks = column_blocks(header, rows, gi)
    widths = [blocks[j].shape[1] for j in cols]
    X = np.hstack([blocks[j] for j in cols]) if cols else np.zeros((n, 1))
    offs = np.cumsum([0] + widths)

    train = [i for i, r in enumerate(rows)
             if r and not all(c.strip() == "" for c in r)
             and i not in (a, b) and goal_value(r, gi) is not None]
    model = None
    use_log = False
    if len(train) >= 5:
        y = np.array([goal_value(rows[i], gi) for i in train])
        use_log = bool(np.all(y > 0))
        model = RandomForestRegressor(n_estimators=300, random_state=0)
        model.fit(X[train], np.log(y) if use_log else y)

    def pred(x):
        p = float(model.predict(x.reshape(1, -1))[0])
        return float(np.exp(p)) if use_log else p

    pa = pred(X[a]) if model else None
    pb = pred(X[b]) if model else None
    va = ya if ya is not None else pa
    vb = yb if yb is not None else pb
    if va is None or vb is None:
        va = vb = 0.0
    better = "a" if va <= vb else "b"

    def desc(y, p):
        return f"{y:.4g} (actual)" if y is not None else (f"{p:.4g} (predicted)" if p is not None else "unknown")

    print(f"Config a (row {a}): bill {desc(ya, pa)}")
    print(f"Config b (row {b}): bill {desc(yb, pb)}")
    win, lose = (a, b) if better == "a" else (b, a)
    print(f"Launch config {better} (row {win}): it has the lower bill, "
          f"{min(va, vb):.4g} vs {max(va, vb):.4g}.")

    diffs = []
    for k, j in enumerate(cols):
        ra = rows[a][j] if j < len(rows[a]) else "?"
        rb = rows[b][j] if j < len(rows[b]) else "?"
        if ra == rb:
            continue
        gain = 0.0
        if model:
            # change in predicted bill of the loser if it took the winner's setting
            xl = X[lose].copy()
            xl[offs[k]:offs[k + 1]] = X[win][offs[k]:offs[k + 1]]
            xw = X[win].copy()
            xw[offs[k]:offs[k + 1]] = X[lose][offs[k]:offs[k + 1]]
            gain = ((pred(X[lose]) - pred(xl)) + (pred(xw) - pred(X[win]))) / 2.0
        diffs.append((gain, j, ra, rb))
    diffs.sort(key=lambda t: -t[0])
    chosen = [d for d in diffs if d[0] > 0][:5] or diffs[:3]

    reasons = []
    print("Settings that differ and explain the gap (estimated bill effect of the winner's setting):")
    for gain, j, ra, rb in chosen:
        reasons.append({"column": header[j], "a": ra, "b": rb})
        print(f"  {header[j]}: a={ra}, b={rb}; effect about {gain:.3g}")
    if not chosen:
        print("  The two configs have identical settings.")
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


def main(path, a, b):
    explain(path, a, b)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("usage: script.py <csv> <row a> <row b>")
        sys.exit(1)
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
