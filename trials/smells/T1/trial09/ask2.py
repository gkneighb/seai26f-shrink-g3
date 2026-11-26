import csv, sys, json, math


def num(v):
    v = v.strip()
    if v.lower() in ("true", "yes"):
        return 1.0
    if v.lower() in ("false", "no"):
        return 0.0
    try:
        return float(v)
    except ValueError:
        return None


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def predict(path, extra=None):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+") or h.endswith("-")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h[:1].isupper()]
    extra = set(extra or [])
    unl, lab = [], []
    for n, row in enumerate(rows):
        if n in extra or all(row[g].strip() == "?" for g in goals):
            unl.append(n)
        elif all(row[g].strip() != "?" for g in goals):
            lab.append(n)
    # features
    raw = {}
    for n, row in enumerate(rows):
        raw[n] = [num(row[i]) if i < len(row) else None for i in feats]
    means = []
    for j in range(len(feats)):
        vals = [raw[n][j] for n in lab if raw[n][j] is not None]
        means.append(sum(vals) / len(vals) if vals else 0.0)

    def tf(n):
        out = []
        for j, v in enumerate(raw[n]):
            if v is None:
                v = means[j]
            out.append(math.log1p(v) if v >= 0 else -math.log1p(-v))
        return out
    X = {n: tf(n) for n in range(len(rows))}
    lo = [min((X[n][j] for n in lab), default=0) for j in range(len(feats))]
    hi = [max((X[n][j] for n in lab), default=1) for j in range(len(feats))]
    for n in X:
        X[n] = [(v - lo[j]) / (hi[j] - lo[j]) if hi[j] > lo[j] else 0.0
                for j, v in enumerate(X[n])]
    guesses = {}
    k = 7
    for n in unl:
        if not lab:
            guesses[str(n)] = {header[g]: 0 for g in goals}
            continue
        ds = sorted(((sum((a - b) ** 2 for a, b in zip(X[n], X[m])), m) for m in lab if m != n))
        nb = ds[:k]
        g_out = {}
        for g in goals:
            tw = pw = 0.0
            for d, m in nb:
                w = 1.0 / (math.sqrt(d) + 0.05)
                tw += w
                pw += w * (num(rows[m][g]) or 0.0)
            p = pw / tw if tw else 0
            g_out[header[g]] = 1 if p >= 0.5 else 0
        guesses[str(n)] = g_out
    return guesses, len(lab)


def main():
    path = sys.argv[1]
    extra = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    guesses, nl = predict(path, extra)
    print(f"Trained on {nl} labelled methods (k-NN); guesses for {len(guesses)} new method(s):")
    for n, g in guesses.items():
        lm = g.get("Is_LM+", 0)
        fe = g.get("Is_FE+", 0)
        label = "both" if lm and fe else "long method" if lm else "feature envy" if fe else "neither"
        print(f"row {n}: {label}")
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main()
