import sys, csv, json, math


def num(v):
    v = v.strip()
    if v == "?" or v == "":
        return None
    lv = v.lower()
    if lv in ("true", "yes"):
        return 1.0
    if lv in ("false", "no"):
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


def predict_all(header, rows, targets):
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h[:1].isupper()]
    train = [i for i in range(len(rows)) if i not in targets
             and all(num(rows[i][g]) is not None for g in goals)]
    # column stats
    means, lo, hi = {}, {}, {}
    for c in feats:
        vals = [num(rows[i][c]) for i in train if c < len(rows[i])]
        vals = [v for v in vals if v is not None]
        means[c] = sum(vals) / len(vals) if vals else 0.0
        lo[c] = min(vals) if vals else 0.0
        hi[c] = max(vals) if vals else 1.0

    def vec(i):
        out = []
        for c in feats:
            v = num(rows[i][c]) if c < len(rows[i]) else None
            if v is None:
                v = means[c]
            rng = hi[c] - lo[c]
            out.append((v - lo[c]) / rng if rng else 0.0)
        return out

    tv = {i: vec(i) for i in train}
    k = 7
    res = {}
    for t in sorted(targets):
        x = vec(t)
        ds = sorted((math.dist(x, tv[i]), i) for i in train)[:k]
        guess = {}
        for g in goals:
            if not ds:
                guess[header[g]] = 0
                continue
            w = tot = 0.0
            for d, i in ds:
                wt = 1.0 / (d + 1e-6)
                w += wt * num(rows[i][g])
                tot += wt
            guess[header[g]] = 1 if w / tot >= 0.5 else 0
        res[str(t)] = guess
    return res


def main():
    header, rows = load(sys.argv[1])
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    if len(sys.argv) > 2:
        targets = {int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()}
    else:
        targets = {i for i, r in enumerate(rows)
                   if all(g < len(r) and r[g].strip() == "?" for g in goals)}
    res = predict_all(header, rows, targets)
    for t, g in res.items():
        lm = g.get("Is_LM+")
        fe = g.get("Is_FE+")
        if lm and fe:
            kind = "both long method and feature envy"
        elif lm:
            kind = "long method"
        elif fe:
            kind = "feature envy"
        else:
            kind = "neither smell"
        print(f"Row {t}: likely {kind}")
    print("RESULT " + json.dumps({"guesses": res}))


if __name__ == "__main__":
    main()
