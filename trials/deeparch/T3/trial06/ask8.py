import sys, csv, json, itertools
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def roles(header):
    inputs, goal = [], None
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h[0].isupper() and h.endswith("-"):
            goal = i
        elif h[0].isupper() and h.endswith("+"):
            continue
        else:
            inputs.append(i)
    return inputs, goal


def to_json_val(s):
    try:
        v = float(s)
        return int(v) if v == int(v) and "." not in s and "e" not in s.lower() else v
    except ValueError:
        return s


def main(path, row_idx):
    header, rows = load(path)
    inputs, goal = roles(header)
    names = [header[i] for i in inputs]
    X = [[r[i].strip() for i in inputs] for r in rows]
    y = []
    for r in rows:
        try:
            y.append(float(r[goal]))
        except ValueError:
            y.append(np.nan)
    y = np.array(y)
    ok = ~np.isnan(y)
    median = float(np.median(y[ok]))
    cur_cost = y[row_idx]
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    enc.fit(X)
    model = RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1, min_samples_leaf=1)
    model.fit(enc.transform([X[i] for i in range(len(X)) if ok[i]]), y[ok])

    base = X[row_idx]
    base_pred = float(model.predict(enc.transform([base]))[0])
    print(f"Row {row_idx}: actual bill {cur_cost:.4f}, model estimate {base_pred:.4f}, typical (median) {median:.4f}")
    if not cur_cost > median:
        print("This row is not above the typical bill; no change needed.")
        print("RESULT " + json.dumps({"changes": {}}))
        return

    vals = [sorted(set(x[j] for x in X)) for j in range(len(names))]

    def evaluate(combos):
        # combos: list of dict col->value
        cand = []
        for c in combos:
            row = list(base)
            for j, v in c.items():
                row[j] = v
            cand.append(row)
        return model.predict(enc.transform(cand))

    best = None
    single_effect = {}
    for k in (1, 2, 3):
        if k == 1:
            cols_sets = [(j,) for j in range(len(names))]
        elif k == 2:
            cols_sets = list(itertools.combinations(range(len(names)), 2))
        else:
            top = sorted(single_effect, key=single_effect.get)[:7]
            cols_sets = list(itertools.combinations(sorted(top), 3))
        combos = []
        for cs in cols_sets:
            opts = [[v for v in vals[j] if v != base[j]] for j in cs]
            for vs in itertools.product(*opts):
                combos.append(dict(zip(cs, vs)))
        if not combos:
            continue
        preds = evaluate(combos)
        if k == 1:
            for c, p in zip(combos, preds):
                j = next(iter(c))
                single_effect[j] = min(single_effect.get(j, 1e18), p)
        idx = np.argsort(preds)
        for i in idx:
            if preds[i] < median:
                best = (combos[i], float(preds[i]))
                break
        if best:
            break

    if not best:
        print("No change of up to 3 knobs is predicted to get this run under the typical bill.")
        print("RESULT " + json.dumps({"changes": {}}))
        return
    combo, p = best
    print(f"Smallest change found ({len(combo)} knob(s)), predicted bill {p:.4f} < {median:.4f}:")
    changes = {}
    for j, v in combo.items():
        print(f"  {names[j]}: {base[j]} -> {v}")
        changes[names[j]] = to_json_val(v)
    print("(Prediction comes from a random-forest model; treat as an estimate.)")
    print("RESULT " + json.dumps({"changes": changes}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
