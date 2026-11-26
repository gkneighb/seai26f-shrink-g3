import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if r and any(c.strip() for c in r)]
    return header, data


def roles(header):
    goals, feats = [], []
    for i, h in enumerate(header):
        if h.endswith("X"):
            continue
        if h.endswith("+") or h.endswith("-"):
            goals.append(i)
        else:
            feats.append(i)
    return goals, feats


def to_num(v):
    try:
        return float(v)
    except Exception:
        return None


def build_features(header, data, feats):
    import numpy as np
    cols = []
    for i in feats:
        raw = [r[i] if i < len(r) else "?" for r in data]
        numeric = header[i][0].isupper()
        if numeric:
            vals = [to_num(v) if v != "?" else None for v in raw]
            known = sorted(v for v in vals if v is not None)
            med = known[len(known) // 2] if known else 0.0
            cols.append([med if v is None else v for v in vals])
        else:
            cats = sorted(set(v for v in raw if v != "?"))
            for c in cats:
                cols.append([1.0 if v == c else 0.0 for v in raw])
    if not cols:
        return np.zeros((len(data), 1))
    return np.array(cols, dtype=float).T


def main():
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor

    path = sys.argv[1]
    extra = set()
    for a in sys.argv[2:]:
        try:
            extra.add(int(a))
        except ValueError:
            pass
    header, data = load(path)
    goals, feats = roles(header)
    X = build_features(header, data, feats)

    def gval(r, g):
        if g >= len(r) or r[g] == "?":
            return None
        return to_num(r[g])

    targets = []
    for n, r in enumerate(data):
        if all(gval(r, g) is None for g in goals) or n in extra:
            targets.append(n)
    tset = set(targets)

    guesses = {}
    for n in targets:
        guesses[str(n)] = {}
    for g in goals:
        tr = [n for n, r in enumerate(data) if n not in tset and gval(r, g) is not None]
        if not tr:
            continue
        y = np.array([gval(data[n], g) for n in tr])
        model = RandomForestRegressor(n_estimators=300, random_state=1, min_samples_leaf=2)
        model.fit(X[tr], y)
        if targets:
            preds = model.predict(X[targets])
            for n, p in zip(targets, preds):
                guesses[str(n)][header[g]] = float(p)

    print("Estimated goals (random forest trained on costed plans); lower is better:")
    for n in targets:
        print("row", n, {k: round(v, 2) for k, v in guesses[str(n)].items()})
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
