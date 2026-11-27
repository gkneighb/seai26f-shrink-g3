import sys
import json
import itertools

import numpy as np

from ask1 import load, to_num, goal_columns
from ask2 import feature_columns, build_features


def risk_index(header):
    for i, h in enumerate(header):
        if h == "RISKS-":
            return i
    return None


def setup(header, data):
    cols = feature_columns(header)
    X = build_features(header, data, cols)
    kept = []
    info = []
    for i in cols:
        h = header[i]
        raw = [r[i].strip() if i < len(r) else "?" for r in data]
        if h[:1].isupper():
            col = [to_num(v) for v in raw]
            cats = None
        else:
            cats = {}
            col = []
            for v in raw:
                if v in ("?", ""):
                    col.append(None)
                else:
                    col.append(float(cats.setdefault(v, len(cats))))
        if not [v for v in col if v is not None]:
            continue
        kept.append(i)
        info.append((i, cats))
    return X, info


def candidates(colvals, cats):
    known = sorted({v for v in colvals if v is not None})
    if cats is None and len(known) > 15:
        arr = np.array(known)
        known = sorted(set(float(np.quantile(arr, q)) for q in np.linspace(0, 1, 15)))
    return known


def fmt(v):
    v = float(v)
    return int(v) if v == int(v) else round(v, 4)


def solve(header, data, row):
    from sklearn.ensemble import RandomForestRegressor
    ri = risk_index(header)
    risks = [to_num(r[ri]) if ri is not None and ri < len(r) else None for r in data]
    known = [(k, v) for k, v in enumerate(risks) if v is not None]
    if not known:
        return None
    thresh = float(np.quantile([v for _, v in known], 0.75))
    X, info = setup(header, data)
    idx = [k for k, _ in known]
    y = np.array([v for _, v in known])
    m = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=1)
    m.fit(X[idx], y)
    base = X[row].copy()
    cur_pred = float(m.predict(base[None, :])[0])
    cur_risk = risks[row]

    options = []  # per feature: list of (value, cost, label)
    for j, (ci, cats) in enumerate(info):
        colvals = list(X[:, j])
        cv = candidates(colvals, cats)
        span = (max(cv) - min(cv)) if cv and max(cv) > min(cv) else 1.0
        inv = {v: k for k, v in cats.items()} if cats is not None else None
        opts = []
        for v in cv:
            if v == base[j]:
                continue
            cost = abs(v - base[j]) / span if cats is None else 1.0
            label = inv[int(v)] if inv is not None else fmt(v)
            if cats is None and header[ci][:1].isupper():
                label = fmt(v)
            opts.append((v, cost, label))
        options.append(opts)

    def evaluate(combos):
        if not combos:
            return []
        Xs = np.tile(base, (len(combos), 1))
        for n, combo in enumerate(combos):
            for j, v, _, _ in combo:
                Xs[n, j] = v
        return m.predict(Xs)

    found = None
    for size in (1, 2):
        combos = []
        for js in itertools.combinations(range(len(info)), size):
            for vals in itertools.product(*[options[j] for j in js]):
                combos.append([(j, o[0], o[1], o[2]) for j, o in zip(js, vals)])
        preds = evaluate(combos)
        best = None
        for combo, p in zip(combos, preds):
            if p < thresh:
                cost = sum(c[2] for c in combo)
                if best is None or cost < best[0]:
                    best = (cost, combo, float(p))
        if best:
            found = best
            break
    if found is None:
        # greedy fallback
        chosen = []
        cur = base.copy()
        pcur = cur_pred
        used = set()
        for _ in range(len(info)):
            bestg = None
            for j in range(len(info)):
                if j in used:
                    continue
                for o in options[j]:
                    Xt = cur.copy()
                    Xt[j] = o[0]
                    p = float(m.predict(Xt[None, :])[0])
                    if bestg is None or p < bestg[0]:
                        bestg = (p, j, o)
            if bestg is None or bestg[0] >= pcur:
                break
            pcur, j, o = bestg
            cur[j] = o[0]
            used.add(j)
            chosen.append((j, o[0], o[1], o[2]))
            if pcur < thresh:
                break
        found = (sum(c[2] for c in chosen), chosen, pcur)
    return thresh, cur_risk, cur_pred, found, info


def main():
    header, data = load(sys.argv[1])
    row = int(sys.argv[2])
    res = solve(header, data, row)
    if res is None:
        print("No RISKS- data available.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    thresh, cur_risk, cur_pred, (cost, combo, p), info = res
    print(f"Row {row}: RISKS-={cur_risk}; the riskiest quarter starts at RISKS- >= {thresh:.4f} "
          f"(model-predicted risk now {cur_pred:.4f}).")
    changes = {}
    for j, v, c, label in combo:
        name = header[info[j][0]]
        old = data[row][info[j][0]].strip()
        changes[name] = label
        print(f"  change {name}: {old} -> {label}")
    if changes:
        print(f"Predicted risk after the change: {p:.4f} "
              f"({'below' if p < thresh else 'not below'} the threshold {thresh:.4f}).")
    else:
        print("No change found that helps.")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main()
