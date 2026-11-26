import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = list(r)
    return header, rows


def to_num(v):
    v = v.strip()
    if v == "?" or v == "":
        return 0.0
    if v.lower() == "true":
        return 1.0
    if v.lower() == "false":
        return 0.0
    try:
        return float(v)
    except ValueError:
        return 0.0


def score_rows(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    goals = [h for h in ("Is_LM+", "Is_FE+") if h in idx]
    scores = []
    for n, row in enumerate(rows):
        if len(row) < len(header):
            row = row + ["?"] * (len(header) - len(row))
        s = 0.0
        for g in goals:
            s += to_num(row[idx[g]])
        # tie-break with heuristic smelliness: size, complexity, foreign data use
        extra = 0.0
        for name, w in (("LOC_method", 0.001), ("CYCLO_method", 0.002),
                        ("ATFD_method", 0.003), ("FANOUT_method", 0.001),
                        ("MAXNESTING_method", 0.002), ("CINT_method", 0.001)):
            if name in idx:
                extra += w * to_num(row[idx[name]])
        scores.append((s, extra, n))
    return scores


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    scores = score_rows(header, rows)
    if len(sys.argv) > 2:
        sel = set()
        for a in sys.argv[2:]:
            try:
                sel.add(int(a))
            except ValueError:
                pass
        scores = [s for s in scores if s[2] in sel]
    scores.sort(key=lambda t: (-t[0], -t[1], t[2]))
    top = scores[:5]
    print("Smelliest methods (row numbers, number of smells flagged, heuristic score):")
    for s, e, n in top:
        print(f"row {n}: smells={int(s)} heuristic={e:.3f}")
    print("RESULT " + json.dumps({"best": [n for _, _, n in top]}))


if __name__ == "__main__":
    main()
