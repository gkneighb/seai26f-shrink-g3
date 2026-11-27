import sys
import json
import math

from ask1 import load, to_num


def build_features(header, rows):
    goals = [h for h in header if h.endswith("+") or h.endswith("-")]
    feats = [h for h in header
             if h[:1].isupper() and h not in goals and not h.endswith("X")]
    idx = {h: i for i, h in enumerate(header)}
    raw = []
    for r in rows:
        vec = []
        for h in feats:
            v = to_num(r[idx[h]]) if idx[h] < len(r) else None
            if v is not None and (math.isnan(v) or math.isinf(v)):
                v = None
            vec.append(v)
        raw.append(vec)
    # fill missing with column median, log-transform, min-max scale
    cols = []
    for j in range(len(feats)):
        vals = sorted(v[j] for v in raw if v[j] is not None)
        med = vals[len(vals) // 2] if vals else 0.0
        col = []
        for v in raw:
            x = v[j] if v[j] is not None else med
            x = math.copysign(math.log1p(abs(x)), x)
            col.append(x)
        lo, hi = min(col), max(col)
        span = hi - lo
        cols.append([(x - lo) / span if span > 0 else 0.0 for x in col])
    X = [[cols[j][i] for j in range(len(feats))] for i in range(len(rows))]
    return goals, X


def predict_knn(X, labels, train_idx, i, k=7):
    dists = []
    xi = X[i]
    for t in train_idx:
        xt = X[t]
        d = math.sqrt(sum((a - b) ** 2 for a, b in zip(xi, xt)))
        dists.append((d, labels[t]))
    dists.sort(key=lambda p: p[0])
    near = dists[:k]
    w1 = w0 = 0.0
    for d, y in near:
        w = 1.0 / (d + 1e-6)
        if y >= 0.5:
            w1 += w
        else:
            w0 += w
    return 1 if w1 > w0 else 0


def guess(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    goals, X = build_features(header, rows)
    gvals = {g: [to_num(r[idx[g]]) if idx[g] < len(r) else None for r in rows]
             for g in goals}
    unlabeled = [i for i in range(len(rows))
                 if all(gvals[g][i] is None for g in goals)]
    guesses = {}
    for g in goals:
        labels = gvals[g]
        train = [i for i in range(len(rows)) if labels[i] is not None
                 and i not in set(unlabeled)]
        ones = sum(1 for i in train if labels[i] >= 0.5)
        for i in unlabeled:
            if not train:
                p = 0
            elif ones == 0 or ones == len(train):
                p = 1 if ones else 0
            else:
                p = predict_knn(X, labels, train, i)
            guesses.setdefault(str(i), {})[g] = p
    return guesses


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    guesses = guess(header, rows)
    print("Guesses for new methods (1 = has smell; Is_LM+ = long method, "
          "Is_FE+ = feature envy):")
    for r, gs in guesses.items():
        lm = gs.get("Is_LM+", 0)
        fe = gs.get("Is_FE+", 0)
        if lm and fe:
            verdict = "both"
        elif lm:
            verdict = "long method"
        elif fe:
            verdict = "feature envy"
        else:
            verdict = "neither"
        print(f"row {r}: {verdict}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
