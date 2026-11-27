import sys
import json
from ask1 import load, num


def val(v):
    s = str(v).strip().lower()
    if s == "true":
        return 1.0
    if s == "false":
        return 0.0
    return num(v)


def is_missing(v):
    return str(v).strip() == "?"


def predict(header, rows, targets_extra=()):
    goals = [i for i, h in enumerate(header) if h in ("Is_LM+", "Is_FE+")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h[:1].isupper()]
    targets = set(targets_extra)
    for n, r in enumerate(rows):
        if goals and all(g >= len(r) or is_missing(r[g]) for g in goals):
            targets.add(n)
    train = [n for n in range(len(rows)) if n not in targets
             and all(g < len(rows[n]) and not is_missing(rows[n][g]) for g in goals)]

    X = [[val(r[i]) if i < len(r) and not is_missing(r[i]) else 0.0 for i in feats]
         for r in rows]
    lo, span = [], []
    for j in range(len(feats)):
        col = [X[n][j] for n in range(len(rows))]
        mn, mx = min(col), max(col)
        lo.append(mn)
        span.append((mx - mn) or 1.0)
    Z = [[(x[j] - lo[j]) / span[j] for j in range(len(feats))] for x in X]

    guesses = {}
    k = 7
    for t in sorted(targets):
        entry = {}
        if train:
            d = sorted(
                (sum((a - b) ** 2 for a, b in zip(Z[t], Z[n])), n) for n in train)[:k]
            for g in goals:
                w = tot = 0.0
                for dist, n in d:
                    wt = 1.0 / (1e-6 + dist ** 0.5)
                    w += wt * val(rows[n][g])
                    tot += wt
                entry[header[g]] = 1 if tot and w / tot >= 0.5 else 0
        else:
            for g in goals:
                entry[header[g]] = 0
        guesses[str(t)] = entry
    return guesses


def main():
    header, rows = load(sys.argv[1])
    extra = []
    for a in sys.argv[2:]:
        try:
            extra.append(int(a))
        except ValueError:
            pass
    extra = [n for n in extra if 0 <= n < len(rows)]
    guesses = predict(header, rows, extra)
    for n, e in guesses.items():
        lm = e.get("Is_LM+", 0)
        fe = e.get("Is_FE+", 0)
        if lm and fe:
            verdict = "both long method and feature envy"
        elif lm:
            verdict = "long method"
        elif fe:
            verdict = "feature envy"
        else:
            verdict = "neither smell"
        print(f"row {n}: guess = {verdict}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
