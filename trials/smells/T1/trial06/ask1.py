import sys, csv, json


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def score_rows(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    goals = [h for h in header if h.endswith("+")]
    gi = [idx[g] for g in goals]
    feats = [i for i, h in enumerate(header)
             if i not in gi and not h.endswith("X") and h[:1].isupper()]
    # normalise features for a similarity-free heuristic
    cols = {}
    for i in feats:
        vals = [num(r[i]) for r in rows if i < len(r)]
        vals = [v for v in vals if v is not None]
        if vals:
            cols[i] = (min(vals), max(vals))
    scores = []
    for n, r in enumerate(rows):
        g = 0.0
        for i in gi:
            v = num(r[i]) if i < len(r) else None
            g += v if v else 0
        # tie-breaker: size/complexity/coupling
        t = 0.0
        for name in ("LOC_method", "CYCLO_method", "ATFD_method",
                     "FDP_method", "MAXNESTING_method", "CC_method",
                     "NOLV_method", "CINT_method"):
            i = idx.get(name)
            if i is None or i not in cols:
                continue
            lo, hi = cols[i]
            v = num(r[i]) if i < len(r) else None
            if v is None or hi == lo:
                continue
            t += (v - lo) / (hi - lo)
        scores.append((g, t, n))
    return scores


def main():
    path = sys.argv[1]
    header, rows = load(path)
    scores = score_rows(header, rows)
    scores.sort(key=lambda s: (-s[0], -s[1], s[2]))
    top = scores[:5]
    print("Smelliest methods (rows numbered from 0), ranked by number of smells "
          "(Is_LM+, Is_FE+), then by size/complexity/coupling:")
    for g, t, n in top:
        print(f"row {n}: smells={int(g)}, complexity score={t:.2f}")
    print("RESULT " + json.dumps({"best": [n for _, _, n in top]}))


if __name__ == "__main__":
    main()
