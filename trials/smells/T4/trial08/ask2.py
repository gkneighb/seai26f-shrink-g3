import sys
import json

from ask1 import load, num


def to_num(v):
    x = num(v)
    if x is not None:
        return x
    s = str(v).strip().lower()
    if s == "true":
        return 1.0
    if s == "false":
        return 0.0
    return None


def build(header, rows):
    goals = [h for h in header if h.endswith("+")]
    feats = [h for h in header
             if h not in goals and h[:1].isupper() and not h.endswith("X")]
    idx = {h: i for i, h in enumerate(header)}

    def get(r, h):
        i = idx[h]
        return r[i] if i < len(r) else "?"

    X = [[(to_num(get(r, h)) if to_num(get(r, h)) is not None else 0.0) for h in feats]
         for r in rows]
    return goals, feats, X, get


def guess(path, targets=None):
    header, rows = load(path)
    goals, feats, X, get = build(header, rows)
    n = len(rows)
    unknown = [i for i in range(n)
               if all(str(get(rows[i], g)).strip() == "?" for g in goals)]
    if targets:
        tset = [t for t in targets if 0 <= t < n]
    else:
        tset = unknown
    tgt = set(tset)
    out = {}
    if not tset:
        return out
    from sklearn.ensemble import RandomForestClassifier
    for g in goals:
        tr = [i for i in range(n)
              if i not in tgt and to_num(get(rows[i], g)) is not None]
        y = [1 if to_num(get(rows[i], g)) > 0 else 0 for i in tr]
        Xt = [X[i] for i in tr]
        if not tr:
            probs = {i: 0.5 for i in tset}
        elif len(set(y)) < 2:
            probs = {i: float(y[0]) for i in tset}
        else:
            m = RandomForestClassifier(n_estimators=300, random_state=0,
                                       min_samples_leaf=2,
                                       class_weight="balanced")
            m.fit(Xt, y)
            p = m.predict_proba([X[i] for i in tset])
            ci = list(m.classes_).index(1)
            probs = {i: float(p[k][ci]) for k, i in enumerate(tset)}
        for i in tset:
            out.setdefault(str(i), {})[g] = round(probs[i], 4)
    return out


def main():
    path = sys.argv[1]
    targets = []
    for a in sys.argv[2:]:
        try:
            targets.append(int(a))
        except ValueError:
            pass
    res = guess(path, targets or None)
    print("Guessed probability that each new method has the smell:")
    for k, v in res.items():
        parts = []
        for g, p in v.items():
            parts.append(f"{g}={p:.2f}")
        lm = v.get("Is_LM+", 0)
        fe = v.get("Is_FE+", 0)
        if lm >= 0.5 and fe >= 0.5:
            verdict = "both"
        elif lm >= 0.5:
            verdict = "long method"
        elif fe >= 0.5:
            verdict = "feature envy"
        else:
            verdict = "neither"
        print(f"row {k}: {', '.join(parts)} -> {verdict}")
    print("RESULT " + json.dumps({"guesses": res}))


if __name__ == "__main__":
    main()
