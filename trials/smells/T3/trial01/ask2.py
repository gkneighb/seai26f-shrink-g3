import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def tofloat(v):
    try:
        return float(v)
    except ValueError:
        return None


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    goal_names = [header[i] for i in goals]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i, h in enumerate(header) if i not in goals and i not in ignore]

    train, test = [], []
    for n, row in enumerate(rows):
        gv = [row[i].strip() for i in goals]
        if all(g == "?" for g in gv):
            test.append(n)
        else:
            train.append(n)

    def fv(row):
        out = []
        for i in feats:
            v = tofloat(row[i].strip())
            out.append(v)
        return out

    import numpy as np
    from sklearn.ensemble import RandomForestClassifier

    Xtr_raw = [fv(rows[n]) for n in train]
    # column medians for imputation
    med = []
    for j in range(len(feats)):
        vals = [x[j] for x in Xtr_raw if x[j] is not None]
        med.append(float(np.median(vals)) if vals else 0.0)

    def fill(x):
        return [med[j] if x[j] is None else x[j] for j in range(len(x))]

    Xtr = np.array([fill(x) for x in Xtr_raw]) if train else np.zeros((0, len(feats)))
    guesses = {}
    preds = {}
    for gi, name in zip(goals, goal_names):
        ys = []
        keep = []
        for k, n in enumerate(train):
            v = tofloat(rows[n][gi].strip())
            if v is not None:
                ys.append(int(round(v)))
                keep.append(k)
        preds[name] = None
        if not ys:
            preds[name] = ("const", 0.0)
        elif len(set(ys)) == 1:
            preds[name] = ("const", float(ys[0]))
        else:
            clf = RandomForestClassifier(n_estimators=200, random_state=1,
                                         class_weight="balanced", min_samples_leaf=2)
            clf.fit(Xtr[keep], ys)
            preds[name] = ("clf", clf)

    for n in test:
        x = np.array([fill(fv(rows[n]))])
        g = {}
        for name in goal_names:
            kind, m = preds[name]
            if kind == "const":
                g[name] = m
            else:
                p = m.predict_proba(x)[0]
                classes = list(m.classes_)
                g[name] = float(p[classes.index(1)]) if 1 in classes else 0.0
        guesses[str(n)] = g

    print("Trained on %d labelled methods; guessed %d new methods." % (len(train), len(test)))
    for n, g in guesses.items():
        lm = g.get("Is_LM+", 0)
        fe = g.get("Is_FE+", 0)
        if lm >= 0.5 and fe >= 0.5:
            verdict = "both"
        elif lm >= 0.5:
            verdict = "long method"
        elif fe >= 0.5:
            verdict = "feature envy"
        else:
            verdict = "neither"
        print("Row %s: P(long method)=%.2f P(feature envy)=%.2f -> %s" % (n, lm, fe, verdict))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
