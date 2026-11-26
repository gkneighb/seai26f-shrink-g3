import csv
import sys
import json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def num(v):
    try:
        return float(v)
    except Exception:
        return None


def heuristic(header, rows):
    names = ["LOC_method", "CYCLO_method", "ATFD_method", "FDP_method",
             "CFNAMM_method", "NOLV_method", "MAXNESTING_method",
             "CINT_method", "FANOUT_method", "NOAV_method", "LAA_method"]
    idx = [header.index(n) for n in names if n in header]
    n = len(rows)
    score = [0.0] * n
    for j in idx:
        vals = [num(r[j]) if j < len(r) else None for r in rows]
        present = sorted(v for v in vals if v is not None)
        if not present:
            continue
        med = present[len(present) // 2]
        vv = [v if v is not None else med for v in vals]
        mean = sum(vv) / n
        sd = (sum((v - mean) ** 2 for v in vv) / n) ** 0.5 or 1.0
        sign = -1.0 if names[0] != "x" and header[j] == "LAA_method" else 1.0
        for i in range(n):
            score[i] += sign * (vv[i] - mean) / sd
    return score


def main():
    header, rows = load(sys.argv[1])
    score = heuristic(header, rows)
    order = sorted(range(len(rows)), key=lambda i: -score[i])
    g1 = header.index("Is_LM+")
    g2 = header.index("Is_FE+")
    k = min(8, len(order))
    labelled = order[:k]
    gv = {}
    for i in labelled:
        a = num(rows[i][g1]) or 0
        b = num(rows[i][g2]) or 0
        gv[i] = a + b
    labelled_sorted = sorted(labelled, key=lambda i: (-gv[i], -score[i]))
    picks = labelled_sorted + [i for i in order[k:]][:max(0, 12 - k)]
    picks = picks[:12]
    print("Recommended methods for deep review (row numbers, best first):")
    for i in picks:
        tag = "checked" if i in gv else "heuristic"
        print(f"row {i} ({tag}, score {score[i]:.2f})")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main()
