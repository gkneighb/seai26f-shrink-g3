import csv
import sys
import json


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
    goals = [h for h in header if h.endswith("+")]
    metrics = [m for m in ("LOC_method", "CYCLO_method", "ATFD_method", "FDP_method",
                           "MAXNESTING_method", "NOLV_method", "CC_method", "CM_method",
                           "FANOUT_method", "CINT_method", "CFNAMM_method") if m in idx]
    maxes = {}
    for m in metrics:
        vals = [num(r[idx[m]]) for r in rows if idx[m] < len(r)]
        vals = [v for v in vals if v is not None]
        maxes[m] = max(vals) if vals and max(vals) > 0 else 1.0
    out = []
    for n, r in enumerate(rows):
        if subset is not None and n not in subset:
            continue
        g = 0.0
        for h in goals:
            v = num(r[idx[h]]) if idx[h] < len(r) else None
            g += v or 0.0
        s = 0.0
        for m in metrics:
            v = num(r[idx[m]]) if idx[m] < len(r) else None
            if v is not None:
                s += v / maxes[m]
        out.append((g, s, n))
    out.sort(key=lambda t: (-t[0], -t[1], t[2]))
    return out


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    subset = None
    if len(sys.argv) > 2:
        try:
            subset = set(int(x) for x in sys.argv[2:])
        except ValueError:
            subset = None
    ranked = score_rows(header, rows, subset)
    top = ranked[:5]
    print("Smelliest methods (Is_LM+ and Is_FE+ flags first, then size/complexity/coupling metrics):")
    for g, s, n in top:
        print(f"row {n}: smell flags={int(g)}, metric score={s:.2f}")
    print("RESULT " + json.dumps({"best": [n for _, _, n in top]}))


if __name__ == "__main__":
    main()
