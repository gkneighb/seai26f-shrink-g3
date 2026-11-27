import sys
import csv
import json
import math


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    data = [[c.strip() for c in r] for r in rows[1:] if any(c.strip() for c in r)]
    return header, data


def goal_columns(header):
    return [i for i, h in enumerate(header) if h and h[0].isupper() and h[-1] == "-"]


def to_num(s):
    if s == "?" or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def score_rows(header, data, candidates):
    gcols = goal_columns(header)
    vals = {}
    for r in candidates:
        row = data[r]
        v = [to_num(row[i]) if i < len(row) else None for i in gcols]
        vals[r] = v
    lo, hi = [], []
    for k in range(len(gcols)):
        col = [vals[r][k] for r in candidates if vals[r][k] is not None]
        lo.append(min(col) if col else 0.0)
        hi.append(max(col) if col else 1.0)
    scores = {}
    for r in candidates:
        total = 0.0
        for k in range(len(gcols)):
            x = vals[r][k]
            if x is None:
                n = 1.0
            else:
                rng = hi[k] - lo[k]
                n = (x - lo[k]) / rng if rng > 0 else 0.0
            total += n * n
        scores[r] = math.sqrt(total / len(gcols))
    return gcols, scores


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, data = load(sys.argv[1])
    candidates = list(range(len(data)))
    if len(sys.argv) > 2:
        sel = []
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    k = int(p)
                except ValueError:
                    continue
                if 0 <= k < len(data):
                    sel.append(k)
        if sel:
            candidates = sorted(set(sel))
    gcols, scores = score_rows(header, data, candidates)
    ranked = sorted(candidates, key=lambda r: (scores[r], r))
    top = ranked[:5]
    print("Plans ranked by closeness to the ideal (all four goals minimised,")
    print("each normalised 0..1; score 0 is best on everything):")
    print("row  score  " + "  ".join(header[i] for i in gcols))
    for r in top:
        print(f"{r:<4} {scores[r]:.3f}  " + "  ".join(data[r][i] for i in gcols))
    print("RESULT " + json.dumps({"best": top}))


if __name__ == "__main__":
    main()
