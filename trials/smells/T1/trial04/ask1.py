import csv
import json
import sys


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


def score_rows(header, rows, subset=None):
    idx = {h: i for i, h in enumerate(header)}
    heur = ["LOC_method", "CYCLO_method", "ATFD_method", "FANOUT_method",
            "MAXNESTING_method", "NOLV_method", "CFNAMM_method", "FDP_method",
            "CC_method", "CINT_method"]
    heur = [h for h in heur if h in idx]
    n = len(rows)
    # max per heuristic column for normalisation
    mx = {}
    for h in heur:
        vals = [num(r[idx[h]]) for r in rows if idx[h] < len(r)]
        vals = [v for v in vals if v is not None]
        mx[h] = max(vals) if vals and max(vals) > 0 else 1.0
    scored = []
    cand = range(n) if subset is None else [i for i in subset if 0 <= i < n]
    for i in cand:
        r = rows[i]

        def g(name):
            if name not in idx or idx[name] >= len(r):
                return 0.0
            v = num(r[idx[name]])
            return v if v is not None else 0.0

        label = g("Is_LM+") + g("Is_FE+")
        h = sum(g(c) / mx[c] for c in heur) / max(len(heur), 1)
        scored.append((label, h, i))
    scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
    return scored


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    subset = None
    if len(sys.argv) > 2:
        subset = []
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    subset.append(int(p))
                except ValueError:
                    pass
    scored = score_rows(header, rows, subset)
    top = scored[:5]
    idx = {h: i for i, h in enumerate(header)}
    print("Smelliest methods (ranked by Long Method / Feature Envy flags, "
          "then by size/complexity/coupling):")
    for label, h, i in top:
        r = rows[i]
        info = ", ".join(
            f"{c}={r[idx[c]]}" for c in ("LOC_method", "CYCLO_method", "ATFD_method", "FANOUT_method")
            if c in idx and idx[c] < len(r))
        print(f"row {i}: smell flags={int(label)}, heuristic={h:.3f}, {info}")
    print("RESULT " + json.dumps({"best": [i for _, _, i in top]}))


if __name__ == "__main__":
    main()
