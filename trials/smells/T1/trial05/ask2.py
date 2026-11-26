import sys
import csv
import json
import math


def to_num(v, cats):
    v = v.strip()
    try:
        return float(v)
    except ValueError:
        pass
    low = v.lower()
    if low in ("true", "yes"):
        return 1.0
    if low in ("false", "no"):
        return 0.0
    if v not in cats:
        cats[v] = float(len(cats))
    return cats[v]


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def main():
    path = sys.argv[1]
    forced = set()
    for a in sys.argv[2:]:
        try:
            forced.add(int(a))
        except ValueError:
            pass
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i, h in enumerate(header) if i not in goals and i not in ignore]

    def is_missing_goal(r):
        return all(r[g].strip() == "?" for g in goals)

    def has_all_goals(r):
        return all(r[g].strip() != "?" for g in goals)

    test_idx = [i for i, r in enumerate(rows) if is_missing_goal(r) or i in forced]
    test_set = set(test_idx)
    train_idx = [i for i, r in enumerate(rows) if i not in test_set and has_all_goals(r)]

    cats = {}
    X = []
    for r in rows:
        X.append([None if r[f].strip() == "?" else to_num(r[f], cats) for f in feats])

    # medians and scales from training rows
    med, sc = [], []
    for j in range(len(feats)):
        vals = sorted(X[i][j] for i in train_idx if X[i][j] is not None)
        if vals:
            m = vals[len(vals) // 2]
            mean = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals)) or 1.0
        else:
            m, sd = 0.0, 1.0
        med.append(m)
        sc.append(sd)
    Z = []
    for row in X:
        Z.append([((v if v is not None else med[j]) - med[j]) / sc[j] for j, v in enumerate(row)])

    Y = {}
    for i in train_idx:
        Y[i] = [1 if float(rows[i][g]) > 0 else 0 for g in goals]

    k = 7
    guesses = {}
    print("Guesses for new methods (1 = has smell):")
    for t in test_idx:
        zt = Z[t]
        ds = []
        for i in train_idx:
            zi = Z[i]
            d = 0.0
            for a, b in zip(zt, zi):
                d += (a - b) ** 2
            ds.append((d, i))
        ds.sort(key=lambda x: x[0])
        nn = ds[:k]
        out = {}
        for gi, g in enumerate(goals):
            if not nn:
                p = 0.0
            else:
                w = [(1.0 / (math.sqrt(d) + 1e-6), i) for d, i in nn]
                tot = sum(x for x, _ in w)
                p = sum(x * Y[i][gi] for x, i in w) / tot
            out[header[g]] = 1 if p >= 0.5 else 0
        guesses[str(t)] = out
        lm = out.get("Is_LM+", 0)
        fe = out.get("Is_FE+", 0)
        if lm and fe:
            verdict = "both long method and feature envy"
        elif lm:
            verdict = "long method"
        elif fe:
            verdict = "feature envy"
        else:
            verdict = "neither"
        print(f"row {t}: {verdict}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
