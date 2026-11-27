import csv
import json
import sys


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def heuristic(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    pos = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method",
           "ATFD_method", "FDP_method", "CFNAMM_method", "FANOUT_method",
           "CINT_method"]
    neg = ["LAA_method"]
    feats = [(c, 1) for c in pos if c in idx] + [(c, -1) for c in neg if c in idx]
    stats = {}
    for c, _ in feats:
        vals = [num(r[idx[c]]) for r in rows if idx[c] < len(r)]
        vals = [v for v in vals if v is not None]
        if not vals:
            continue
        m = sum(vals) / len(vals)
        sd = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5 or 1.0
        stats[c] = (m, sd)
    scores = []
    for r in rows:
        s = 0.0
        for c, sign in feats:
            if c not in stats or idx[c] >= len(r):
                continue
            v = num(r[idx[c]])
            if v is None:
                continue
            m, sd = stats[c]
            z = max(-3.0, min(5.0, (v - m) / sd))
            s += sign * z
        scores.append(s)
    return scores


def main():
    path = sys.argv[1]
    header, rows = load(path)
    scores = heuristic(header, rows)
    order = sorted(range(len(rows)), key=lambda i: -scores[i])
    cand = order[:12]
    g = [header.index("Is_LM+"), header.index("Is_FE+")]
    labelled = list(cand)
    val = {}
    for i in cand:
        val[i] = sum(num(rows[i][c]) or 0 for c in g)
    picks = sorted(cand, key=lambda i: (-val[i], -scores[i]))
    print("Recommended methods to deep-review (row numbers, worst first):")
    for i in picks:
        print(f"row {i}: smell goals sum={val[i]:.0f}, heuristic score={scores[i]:.2f}")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
