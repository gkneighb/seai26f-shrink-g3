import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def num(v):
    try:
        return float(v)
    except Exception:
        return None


def main():
    from sklearn.ensemble import RandomForestClassifier
    import numpy as np

    path = sys.argv[1]
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i in range(len(header)) if i not in goals and i not in ignore]

    def fv(row):
        out = []
        for i in feats:
            v = row[i].strip() if i < len(row) else "?"
            if v in ("True", "TRUE", "true"):
                out.append(1.0)
            elif v in ("False", "FALSE", "false"):
                out.append(0.0)
            else:
                n = num(v)
                out.append(n if n is not None else 0.0)
        return out

    def known(row, g):
        return g < len(row) and row[g].strip() not in ("?", "")

    train = [k for k, r in enumerate(rows) if all(known(r, g) for g in goals)]
    test = [k for k, r in enumerate(rows) if all(not known(r, g) for g in goals)]

    guesses = {}
    preds = {k: {} for k in test}
    for g in goals:
        name = header[g]
        ys = []
        Xs = []
        for k in train:
            y = num(rows[k][g])
            if y is None:
                continue
            Xs.append(fv(rows[k]))
            ys.append(int(round(y)))
        for k in test:
            if not Xs:
                preds[k][name] = 0
                continue
            break
        if not Xs or not test:
            continue
        if len(set(ys)) < 2:
            for k in test:
                preds[k][name] = float(ys[0])
            continue
        clf = RandomForestClassifier(n_estimators=200, random_state=0,
                                     class_weight="balanced", min_samples_leaf=2)
        clf.fit(np.array(Xs), np.array(ys))
        P = clf.predict_proba(np.array([fv(rows[k]) for k in test]))
        classes = list(clf.classes_)
        for j, k in enumerate(test):
            p = P[j][classes.index(1)] if 1 in classes else 0.0
            preds[k][name] = round(float(p), 4)

    for k in test:
        guesses[str(k)] = preds[k]

    print("Estimated probability that each new method is a long method (Is_LM+) "
          "and/or has feature envy (Is_FE+):")
    for k in test:
        p = preds[k]
        lm = p.get("Is_LM+", 0)
        fe = p.get("Is_FE+", 0)
        if lm >= 0.5 and fe >= 0.5:
            verdict = "both"
        elif lm >= 0.5:
            verdict = "long method"
        elif fe >= 0.5:
            verdict = "feature envy"
        else:
            verdict = "neither"
        print(f"row {k}: LM={lm}, FE={fe} -> {verdict}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
