import sys, csv, json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def num(v):
    try:
        return float(v)
    except Exception:
        return 0.0


def score_rows(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    goals = [idx[h] for h in ("Is_LM+", "Is_FE+") if h in idx]
    feats = [i for i, h in enumerate(header)
             if i not in goals and not h.endswith("X") and h[:1].isupper()]
    # heuristic smell score from feature magnitudes (normalized)
    cols = {}
    for i in feats:
        vals = [num(r[i]) if i < len(r) else 0.0 for r in rows]
        mx = max(vals) if vals else 0
        mn = min(vals) if vals else 0
        cols[i] = (vals, mn, (mx - mn) or 1.0)
    key = ["LOC_method", "CYCLO_method", "ATFD_method", "FDP_method",
           "MAXNESTING_method", "NOLV_method", "CINT_method", "CFNAMM_method",
           "FANOUT_method", "CC_method"]
    kidx = [idx[k] for k in key if k in idx]
    scores = []
    for n, r in enumerate(rows):
        gs = sum(num(r[g]) for g in goals if g < len(r))
        h = sum((cols[i][0][n] - cols[i][1]) / cols[i][2] for i in kidx)
        scores.append((gs, h, n))
    return scores


def main():
    header, rows = load(sys.argv[1])
    scores = score_rows(header, rows)
    scores.sort(key=lambda t: (-t[0], -t[1], t[2]))
    top = scores[:5]
    print("Smelliest methods (rows numbered from 0), ranked by known smell labels, then size/complexity/coupling:")
    for gs, h, n in top:
        print(f"row {n}: smell flags={int(gs)}, heuristic={h:.3f}")
    print("RESULT " + json.dumps({"best": [n for _, _, n in top]}))


if __name__ == "__main__":
    main()
