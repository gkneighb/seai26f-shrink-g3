import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    return header, rows


def to_num(v):
    v = v.strip()
    if v == "?" or v == "":
        return None
    if v.lower() == "true":
        return 1.0
    if v.lower() == "false":
        return 0.0
    try:
        return float(v)
    except ValueError:
        return None


def score_rows(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    goals = [h for h in header if h.endswith("+")]
    gi = [idx[g] for g in goals]
    scores = []
    for n, r in enumerate(rows):
        s = 0.0
        for i in gi:
            if i < len(r):
                v = to_num(r[i])
                if v is not None:
                    s += v
        # tie-breaker: size/complexity signals
        extra = 0.0
        for name, w in (("LOC_method", 0.001), ("CYCLO_method", 0.001),
                        ("ATFD_method", 0.001), ("FANOUT_method", 0.0005),
                        ("MAXNESTING_method", 0.0005)):
            if name in idx and idx[name] < len(r):
                v = to_num(r[idx[name]])
                if v is not None:
                    extra += w * v
        scores.append((s + extra * 0.01 + 0 * n, n))
    return scores, goals


def main():
    path = sys.argv[1]
    header, rows = load(path)
    if len(sys.argv) > 2:
        pass
    scores, goals = score_rows(header, rows)
    scores.sort(key=lambda t: (-t[0], t[1]))
    best = [n for _, n in scores[:5]]
    print("Smelliest methods (rows, 0-indexed), ranked by number of goal smells "
          "(%s) with size/complexity as tie-breaker:" % ", ".join(goals))
    for s, n in scores[:5]:
        print("row %d score %.4f" % (n, s))
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
