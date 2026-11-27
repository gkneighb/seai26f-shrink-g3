import sys
import json

from ask1 import load, num


def run(header, rows, warm=10, every=5):
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor

    goals = [h for h in header if h.endswith("+")]
    gidx = [header.index(g) for g in goals]
    cols = [i for i, h in enumerate(header)
            if h not in goals and h[:1].isupper() and not h.endswith("X")]

    def feat(r):
        out = []
        for i in cols:
            v = num(r[i]) if i < len(r) and r[i] != "?" else None
            out.append(0.0 if v is None else v)
        return out

    def target(r):
        t = 0.0
        for gi in gidx:
            v = num(r[gi]) if gi < len(r) and r[gi] != "?" else None
            t += 0.0 if v is None else v
        return t

    X, y = [], []
    model = None
    preds = []
    flagged = []
    since = 0
    for n, r in enumerate(rows):
        f = feat(r)
        if len(X) >= warm and (model is None or since >= every):
            if len(set(y)) > 1:
                model = RandomForestRegressor(n_estimators=100, random_state=0,
                                              min_samples_leaf=2, n_jobs=1)
                model.fit(np.array(X), np.array(y))
            since = 0
        if model is not None:
            p = float(model.predict(np.array([f]))[0])
            if len(preds) >= 5:
                thr = float(np.quantile(preds, 0.75))
            else:
                thr = float(np.mean(y)) + 0.5
            budget_ok = len(flagged) <= 0.25 * (n + 1) + 1
            if p > 0 and p >= thr and budget_ok:
                flagged.append(n)
            preds.append(p)
        # goals revealed after decision
        X.append(f)
        y.append(target(r))
        since += 1
    return flagged


def main():
    header, rows = load(sys.argv[1])
    flagged = run(header, rows)
    print(f"Flagged {len(flagged)} of {len(rows)} rows as likely worst offenders:")
    print(", ".join(str(n) for n in flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main()
