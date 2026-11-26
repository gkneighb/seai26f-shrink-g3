import sys
import json
import itertools

import numpy as np

from ask1 import load
from ask2 import goal_value, GOAL
from ask6 import column_blocks


def fmt(v):
    v = float(v)
    if abs(v - round(v)) < 1e-9:
        return int(round(v))
    return float(f"{v:.6g}")


def advise(path, row):
    from sklearn.ensemble import RandomForestRegressor

    header, rows = load(path)
    gi = header.index(GOAL)
    n = len(rows)
    if not (0 <= row < n):
        print("Row number out of range.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    goals = [goal_value(r, gi) if r and not all(c.strip() == "" for c in r) else None for r in rows]
    allv = [g for g in goals if g is not None]
    if not allv:
        print("No bills in data.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    med = float(np.median(allv))
    actual = goals[row]

    cols, blocks = column_blocks(header, rows, gi)
    widths = [blocks[j].shape[1] for j in cols]
    X = np.hstack([blocks[j] for j in cols])
    offs = np.cumsum([0] + widths)

    train = [i for i in range(n) if goals[i] is not None and i != row]
    y = np.array([goals[i] for i in train])
    use_log = bool(np.all(y > 0))
    model = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1)
    model.fit(X[train], np.log(y) if use_log else y)

    def predict(M):
        p = model.predict(M)
        return np.exp(p) if use_log else p

    x0 = X[row].copy()
    p0 = float(predict(x0.reshape(1, -1))[0])
    cur = actual if actual is not None else p0
    print(f"Row {row}: bill {cur:.4g}" + (" (actual)" if actual is not None else " (predicted)")
          + f"; typical (median) bill {med:.4g}")
    if cur <= med:
        print("This config is already at or under the typical bill; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    def est(pn):
        if actual is not None and use_log:
            return actual * pn / p0
        if actual is not None:
            return actual + pn - p0
        return pn

    target = med * 0.97
    knobs = []
    for k, j in enumerate(cols):
        if widths[k] != 1:
            continue
        col = X[:, offs[k]]
        u = np.unique(col)
        rng = float(u.max() - u.min())
        if rng <= 0:
            continue
        if len(u) > 25:
            u = np.unique(np.quantile(col, np.linspace(0, 1, 25)))
        u = u[u != x0[offs[k]]]
        if len(u) == 0:
            continue
        knobs.append((k, j, u, rng))

    def apply(changes):
        x = x0.copy()
        for k, v in changes:
            x[offs[k]] = v
        return x

    best = None
    # single knob
    for k, j, u, rng in knobs:
        M = np.tile(x0, (len(u), 1))
        M[:, offs[k]] = u
        e = est(predict(M))
        for v, ev in zip(u, e):
            if ev < target:
                d = abs(v - x0[offs[k]]) / rng
                if best is None or d < best[0]:
                    best = (d, [(k, j, v)], ev)
    # pairs
    if best is None:
        for (k1, j1, u1, r1), (k2, j2, u2, r2) in itertools.combinations(knobs, 2):
            a = u1[np.linspace(0, len(u1) - 1, min(len(u1), 15)).astype(int)]
            b = u2[np.linspace(0, len(u2) - 1, min(len(u2), 15)).astype(int)]
            combos = list(itertools.product(a, b))
            M = np.tile(x0, (len(combos), 1))
            for t, (va, vb) in enumerate(combos):
                M[t, offs[k1]] = va
                M[t, offs[k2]] = vb
            e = est(predict(M))
            for (va, vb), ev in zip(combos, e):
                if ev < target:
                    d = abs(va - x0[offs[k1]]) / r1 + abs(vb - x0[offs[k2]]) / r2
                    if best is None or d < best[0]:
                        best = (d, [(k1, j1, va), (k2, j2, vb)], ev)
    # greedy fallback
    if best is None:
        x = x0.copy()
        chosen = {}
        ev = cur
        for _ in range(len(knobs)):
            step = None
            for k, j, u, rng in knobs:
                if k in chosen:
                    continue
                M = np.tile(x, (len(u), 1))
                M[:, offs[k]] = u
                e = est(predict(M))
                t = int(np.argmin(e))
                if step is None or e[t] < step[0]:
                    step = (e[t], k, j, u[t])
            if step is None or step[0] >= ev:
                break
            ev, k, j, v = step
            x[offs[k]] = v
            chosen[k] = (k, j, v)
            if ev < target:
                break
        if chosen:
            best = (0, list(chosen.values()), ev)

    if best is None:
        print("No knob change found that brings the bill under the typical run.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    changes = {}
    print("Smallest knob change that should bring the bill under typical:")
    for k, j, v in best[1]:
        changes[header[j]] = fmt(v)
        print(f"  {header[j]}: {fmt(x0[offs[k]])} -> {fmt(v)}")
    print(f"Estimated bill after change: about {best[2]:.4g} (typical {med:.4g}).")
    print("RESULT " + json.dumps({"changes": changes}))


def main(path, row):
    advise(path, row)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("usage: script.py <csv> <row>")
        sys.exit(1)
    main(sys.argv[1], int(sys.argv[2]))
