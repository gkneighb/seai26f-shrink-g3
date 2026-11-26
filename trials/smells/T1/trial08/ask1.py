import sys, csv, json


def num(v):
    try:
        return float(v)
    except Exception:
        return None


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = list(r)
    return header, rows


def score_rows(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    goals = [h for h in header if h.endswith("+")]
    # numeric feature columns (upper-case first letter, not goals, not ignored)
    feats = [h for h in header
             if h[:1].isupper() and not h.endswith(("+", "-", "X"))]
    # compute column ranges for normalisation
    stats = {}
    for h in feats:
        vals = [num(r[idx[h]]) for r in rows if idx[h] < len(r)]
        vals = [v for v in vals if v is not None]
        if vals:
            stats[h] = (min(vals), max(vals))
    # correlation-ish weights: mean difference between smelly and not
    smelly = []
    for r in rows:
        s = 0.0
        for g in goals:
            v = num(r[idx[g]]) if idx[g] < len(r) else None
            if v:
                s += v
        smelly.append(s)
    weights = {}
    for h in feats:
        if h not in stats:
            continue
        lo, hi = stats[h]
        if hi == lo:
            continue
        pos, neg = [], []
        for r, s in zip(rows, smelly):
            v = num(r[idx[h]])
            if v is None:
                continue
            n = (v - lo) / (hi - lo)
            (pos if s > 0 else neg).append(n)
        if pos and neg:
            weights[h] = sum(pos) / len(pos) - sum(neg) / len(neg)
    scores = []
    for r in rows:
        sc = 0.0
        for h, w in weights.items():
            v = num(r[idx[h]])
            if v is None:
                continue
            lo, hi = stats[h]
            sc += w * (v - lo) / (hi - lo)
        scores.append(sc)
    return scores, smelly, weights


def main():
    header, rows = load(sys.argv[1])
    scores, smelly, weights = score_rows(header, rows)
    order = sorted(range(len(rows)), key=lambda i: (-smelly[i], -scores[i]))
    # Known smelly rows first; ties broken by feature-based score.
    top = order[:5]
    print("Smelliest methods (row numbers, 0-based):")
    for i in top:
        print(f"row {i}: smell flags={smelly[i]:g}, score={scores[i]:.3f}")
    print("RESULT " + json.dumps({"best": top}))


if __name__ == "__main__":
    main()
