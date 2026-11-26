import csv
import json
import sys

GOALS = ["Is_LM+", "Is_FE+"]
HEUR = ["LOC_method", "CYCLO_method", "ATFD_method", "MAXNESTING_method",
        "NOLV_method", "FANOUT_method", "CFNAMM_method", "FDP_method"]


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


def analyse(path, only=None):
    header, rows = load(path)
    idx = {h: i for i, h in enumerate(header)}

    def val(row, name):
        if name not in idx or idx[name] >= len(row):
            return 0.0
        v = num(row[idx[name]])
        return 0.0 if v is None else v

    maxes = {}
    for h in HEUR:
        maxes[h] = max([val(r, h) for r in rows] + [1e-9])

    scored = []
    cand = range(len(rows)) if not only else [i for i in only if 0 <= i < len(rows)]
    for i in cand:
        r = rows[i]
        g = sum(val(r, k) for k in GOALS)
        h = sum(val(r, k) / maxes[k] for k in HEUR if maxes[k] > 0)
        scored.append((g, h, i))
    scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
    return scored[:5], len(rows)


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    only = None
    if len(sys.argv) > 2:
        only = []
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    only.append(int(p))
                except ValueError:
                    pass
    top, n = analyse(sys.argv[1], only)
    print(f"Smelliest methods (of {n} rows): ranked by Is_LM+ and Is_FE+ flags, "
          "then by size/complexity/coupling.")
    for g, h, i in top:
        print(f"row {i}: smell flags={int(g)}, complexity score={h:.3f}")
    print("RESULT " + json.dumps({"best": [i for _, _, i in top]}))


if __name__ == "__main__":
    main()
