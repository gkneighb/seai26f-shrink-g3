import sys
import json

from ask1 import load, num


def feature_cols(header):
    return [i for i, h in enumerate(header)
            if h[:1].isupper() and not h.endswith(("+", "-", "X"))]


def build_matrix(rows, feats):
    X = []
    for r in rows:
        X.append([(num(r[i]) if i < len(r) else None) or 0.0 for i in feats])
    return X


def is_missing(row, gi):
    return all(g >= len(row) or row[g].strip() == "?" for g in gi)


def guess(header, rows, targets):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier

    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    feats = feature_cols(header)
    X = np.array(build_matrix(rows, feats), dtype=float)
    unknown = set(targets)
    train = [i for i in range(len(rows)) if i not in unknown and not is_missing(rows[i], goals)]
    out = {}
    for t in targets:
        out[str(t)] = {}
    for g in goals:
        name = header[g]
        tr = [i for i in train if g < len(rows[i]) and num(rows[i][g]) is not None]
        y = np.array([1 if num(rows[i][g]) > 0 else 0 for i in tr]) if tr else np.array([])
        if len(tr) == 0:
            preds = {t: 0 for t in targets}
        elif len(set(y.tolist())) < 2:
            preds = {t: int(y[0]) for t in targets}
        else:
            m = RandomForestClassifier(n_estimators=300, random_state=0,
                                       class_weight="balanced", min_samples_leaf=2)
            m.fit(X[tr], y)
            if targets:
                p = m.predict_proba(X[targets])[:, 1]
                preds = {t: int(p[k] >= 0.5) for k, t in enumerate(targets)}
            else:
                preds = {}
        for t in targets:
            out[str(t)][name] = preds[t]
    return out


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    if len(sys.argv) > 2:
        targets = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
        targets = [t for t in targets if 0 <= t < len(rows)]
    else:
        targets = [i for i, r in enumerate(rows) if is_missing(r, goals)]
    guesses = guess(header, rows, targets)
    for t in targets:
        g = guesses[str(t)]
        lm = g.get("Is_LM+", 0)
        fe = g.get("Is_FE+", 0)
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
