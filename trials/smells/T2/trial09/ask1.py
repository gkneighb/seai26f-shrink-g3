import sys
import csv
import json


def to_num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def score_rows(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    goals = [h for h in header if h.endswith("+")]
    # numeric feature columns (upper-case first letter, not goals, not ignored)
    feats = [h for h in header
             if h[:1].isupper() and not h.endswith("+") and not h.endswith("-")
             and not h.endswith("X")]
    # rank-based smell indicators: use goal columns plus heuristic size/complexity
    heur = ["LOC_method", "CYCLO_method", "ATFD_method", "FDP_method",
            "MAXNESTING_method", "CC_method", "CM_method", "FANOUT_method",
            "NOLV_method", "CINT_method", "CDISP_method", "NOP_method"]
    heur = [h for h in heur if h in idx]
    # normalisation
    maxes = {}
    for h in heur:
        vals = [to_num(r[idx[h]]) for r in rows if idx[h] < len(r)]
        vals = [v for v in vals if v is not None]
        maxes[h] = max(vals) if vals and max(vals) > 0 else 1.0
    scores = []
    for n, r in enumerate(rows):
        g = 0.0
        for h in goals:
            v = to_num(r[idx[h]]) if idx[h] < len(r) else None
            if v:
                g += v
        hs = 0.0
        for h in heur:
            v = to_num(r[idx[h]]) if idx[h] < len(r) else None
            if v is not None:
                hs += v / maxes[h]
        scores.append((g, hs, n))
    return scores


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    scores = score_rows(header, rows)
    if len(sys.argv) > 2:
        want = set()
        for a in sys.argv[2:]:
            try:
                want.add(int(a))
            except ValueError:
                pass
        scores = [s for s in scores if s[2] in want]
    ranked = sorted(scores, key=lambda s: (-s[0], -s[1], s[2]))
    top = ranked[:5]
    print("Smelliest methods (rows numbered from 0), ranked by number of smells "
          "flagged (Is_LM+, Is_FE+) then by size/coupling/complexity:")
    for g, hs, n in top:
        print(f"row {n}: smells flagged={int(g)}, complexity score={hs:.3f}")
    print("RESULT " + json.dumps({"best": [s[2] for s in top]}))


if __name__ == "__main__":
    main()
