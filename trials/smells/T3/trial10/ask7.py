import csv
import sys
import json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def to_float(v):
    try:
        return float(v)
    except Exception:
        return None


def zcol(vals):
    known = sorted(v for v in vals if v is not None)
    med = known[len(known) // 2] if known else 0.0
    xs = [med if v is None else v for v in vals]
    n = len(xs)
    m = sum(xs) / n
    sd = (sum((x - m) ** 2 for x in xs) / n) ** 0.5 or 1.0
    return [(x - m) / sd for x in xs]


def heuristic(header, rows):
    idx = {h: i for i, h in enumerate(header)}
    pos = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method",
           "ATFD_method", "CFNAMM_method", "FANOUT_method", "NOP_method"]
    neg = ["LAA_method"]
    score = [0.0] * len(rows)
    for names, sign in ((pos, 1), (neg, -1)):
        for n in names:
            if n not in idx:
                continue
            col = zcol([to_float(r[idx[n]]) if idx[n] < len(r) else None for r in rows])
            for i, z in enumerate(col):
                score[i] += sign * z
    return score


def main():
    header, rows = load(sys.argv[1])
    score = heuristic(header, rows)
    order = sorted(range(len(rows)), key=lambda i: -score[i])
    cand = order[:12]
    gi = [header.index("Is_LM+"), header.index("Is_FE+")]
    actual = {}
    for i in cand:
        actual[i] = sum(to_float(rows[i][g]) or 0.0 for g in gi)
    picks = sorted(cand, key=lambda i: (-actual[i], -score[i]))
    print("Review these 12 methods (row numbers, best first):")
    for i in picks:
        print(f"row {i}: smells={actual[i]:.0f}, heuristic={score[i]:.2f}")
    print("RESULT " + json.dumps({"labelled": cand, "picks": picks}))


if __name__ == "__main__":
    main()
