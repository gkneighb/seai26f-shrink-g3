import sys, json
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from ask1 import load, goal_indices


def to_float(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def feature_columns(header, gi):
    cols = []
    for i, h in enumerate(header):
        if i in gi or h.endswith("X") or h.endswith("+") or h.endswith("-"):
            continue
        cols.append(i)
    return cols


def build_features(header, rows, cols):
    mats = []
    for i in cols:
        raw = [(r[i].strip() if i < len(r) else "?") for r in rows]
        if header[i][0].isupper():
            vals = [to_float(x) if x != "?" else None for x in raw]
            good = [v for v in vals if v is not None]
            if len(good) < max(1, len(vals) // 2):
                continue
            med = float(np.median(good))
            mats.append([[med if v is None else v] for v in vals])
        else:
            cats = sorted(set(x for x in raw))
            if len(cats) > 30:
                continue
            mats.append([[1.0 if x == c else 0.0 for c in cats] for x in raw])
    if not mats:
        return np.zeros((len(rows), 1))
    return np.hstack([np.array(m, dtype=float) for m in mats])


def predict(path, targets_arg=None):
    header, rows = load(path)
    gi = goal_indices(header)
    names = [header[i] for i in gi]
    cols = feature_columns(header, gi)
    X = build_features(header, rows, cols)

    def goals(r):
        out = []
        for i in gi:
            v = to_float(r[i]) if i < len(r) else None
            if v is None:
                return None
            out.append(v)
        return out

    known = {}
    missing = []
    for n, r in enumerate(rows):
        g = goals(r)
        if g is not None:
            known[n] = g
        elif all((r[i].strip() == "?" if i < len(r) else True) for i in gi):
            missing.append(n)
    targets = sorted(targets_arg) if targets_arg else missing
    targets = [t for t in targets if 0 <= t < len(rows)]
    train = [n for n in known if n not in set(targets)]
    guesses = {}
    if not train or not targets:
        return names, guesses
    Y = np.array([known[n] for n in train])
    model = RandomForestRegressor(n_estimators=300, random_state=1, min_samples_leaf=1)
    model.fit(X[train], Y)
    pred = model.predict(X[targets])
    for t, p in zip(targets, pred):
        guesses[str(t)] = {nm: round(float(v), 4) for nm, v in zip(names, p)}
    return names, guesses


def main():
    path = sys.argv[1]
    targets = [int(x) for x in sys.argv[2:]] or None
    names, guesses = predict(path, targets)
    print("Predicted goals (random forest trained on rows with known goals):")
    for k, g in guesses.items():
        print(f"row {k}: " + " ".join(f"{nm}={v:g}" for nm, v in g.items()))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
