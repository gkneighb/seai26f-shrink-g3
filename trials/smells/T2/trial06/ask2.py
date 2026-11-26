import sys
import json
import math

from ask1 import load, to_num


def num(v):
    x = to_num(v)
    if x is not None:
        return x
    s = str(v).strip().lower()
    if s in ("true", "yes"):
        return 1.0
    if s in ("false", "no"):
        return 0.0
    return None


def train_logreg(X, y, epochs=400, lr=0.5):
    n = len(X)
    d = len(X[0]) if n else 0
    pos = sum(y)
    neg = n - pos
    if pos == 0 or neg == 0:
        return None, (1 if pos else 0)
    wp = n / (2.0 * pos)
    wn = n / (2.0 * neg)
    w = [0.0] * d
    b = 0.0
    for _ in range(epochs):
        gw = [0.0] * d
        gb = 0.0
        for xi, yi in zip(X, y):
            z = b + sum(wj * xj for wj, xj in zip(w, xi))
            z = max(-30, min(30, z))
            p = 1 / (1 + math.exp(-z))
            e = (p - yi) * (wp if yi else wn)
            for j in range(d):
                gw[j] += e * xi[j]
            gb += e
        for j in range(d):
            w[j] -= lr * gw[j] / n
        b -= lr * gb / n
    return (w, b), None


def predict(model, const, x):
    if model is None:
        return float(const)
    w, b = model
    z = b + sum(wj * xj for wj, xj in zip(w, x))
    z = max(-30, min(30, z))
    p = 1 / (1 + math.exp(-z))
    return 1 if p >= 0.5 else 0


def main():
    path = sys.argv[1]
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    feats = [i for i, h in enumerate(header)
             if i not in goals and i not in ignore and h[:1].isupper()]

    def cell(r, i):
        return r[i].strip() if i < len(r) else "?"

    extra = set()
    for a in sys.argv[2:]:
        try:
            extra.add(int(a))
        except ValueError:
            pass
    targets = [k for k, r in enumerate(rows)
               if k in extra or all(cell(r, g) == "?" for g in goals)]
    tset = set(targets)

    # normalisation
    stats = {}
    for i in feats:
        nums = [num(r[i]) for r in rows if i < len(r)]
        nums = [v for v in nums if v is not None]
        lo = min(nums) if nums else 0.0
        hi = max(nums) if nums else 1.0
        mean = sum(nums) / len(nums) if nums else 0.0
        stats[i] = (lo, hi if hi > lo else lo + 1, mean)

    def vec(r):
        out = []
        for i in feats:
            lo, hi, mean = stats[i]
            v = num(r[i]) if i < len(r) else None
            if v is None:
                v = mean
            out.append((v - lo) / (hi - lo))
        return out

    guesses = {}
    for k in targets:
        guesses[str(k)] = {}
    for g in goals:
        X, y = [], []
        for k, r in enumerate(rows):
            if k in tset:
                continue
            v = to_num(cell(r, g))
            if v is None:
                continue
            X.append(vec(r))
            y.append(1 if v > 0 else 0)
        if X:
            model, const = train_logreg(X, y)
        else:
            model, const = None, 0
        for k in targets:
            guesses[str(k)][header[g]] = predict(model, const, vec(rows[k]))

    print("Guessed smells for new methods (1 = has smell):")
    for k in targets:
        desc = ", ".join(f"{h}={v}" for h, v in guesses[str(k)].items())
        lm = guesses[str(k)].get("Is_LM+", 0)
        fe = guesses[str(k)].get("Is_FE+", 0)
        verdict = "both" if lm and fe else "long method" if lm else "feature envy" if fe else "neither"
        print(f"row {k}: {verdict} ({desc})")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
