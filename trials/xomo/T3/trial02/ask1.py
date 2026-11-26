import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = [h.strip() for h in next(rd)]
        rows = [r for r in rd if r]
    return header, rows


def to_num(s):
    s = s.strip()
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def goal_columns(header):
    return [i for i, h in enumerate(header) if h.endswith("-") or h.endswith("+")]


def score_rows(header, rows):
    gi = goal_columns(header)
    data = [[to_num(r[i]) if i < len(r) else None for i in gi] for r in rows]
    stats = []
    for k in range(len(gi)):
        vals = [d[k] for d in data if d[k] is not None]
        lo, hi = (min(vals), max(vals)) if vals else (0.0, 1.0)
        stats.append((lo, hi))
    scores = []
    for d in data:
        total = 0.0
        for k, v in enumerate(d):
            lo, hi = stats[k]
            if v is None:
                n = 1.0
            else:
                n = (v - lo) / (hi - lo) if hi > lo else 0.0
            if header[gi[k]].endswith("+"):
                n = 1.0 - n
            total += n * n
        scores.append((total / len(gi)) ** 0.5)
    return scores


def main():
    path = sys.argv[1]
    header, rows = load(path)
    scores = score_rows(header, rows)
    cand = list(range(len(rows)))
    if len(sys.argv) > 2:
        sel = []
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    sel.append(int(p))
                except ValueError:
                    pass
        sel = [i for i in sel if 0 <= i < len(rows)]
        if sel:
            cand = sel
    cand.sort(key=lambda i: scores[i])
    best = cand[:5]
    gi = goal_columns(header)
    print("Best plans: closest to ideal (all four goals minimised, normalised) ")
    for i in best:
        vals = ", ".join(f"{header[j]}={rows[i][j]}" for j in gi)
        print(f"row {i}: distance={scores[i]:.4f}  {vals}")
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
