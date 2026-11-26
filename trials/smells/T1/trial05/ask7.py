import csv
import sys


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return 0.0


def rank_scores(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    n = max(len(values) - 1, 1)
    r = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2 / n
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def heuristic(header, rows):
    plus = {"LOC_method": 1, "CYCLO_method": 1, "MAXNESTING_method": 1,
            "NOLV_method": 1, "ATFD_method": 1.5, "CFNAMM_method": 0.5,
            "FANOUT_method": 0.5, "CINT_method": 0.5, "NOAV_method": 0.5,
            "LAA_method": -1, "FDP_method": -0.3}
    total = [0.0] * len(rows)
    for name, w in plus.items():
        if name not in header:
            continue
        idx = header.index(name)
        vals = [num(r[idx]) if idx < len(r) else 0.0 for r in rows]
        rs = rank_scores(vals)
        for i, s in enumerate(rs):
            total[i] += w * s
    return total


def main():
    path = sys.argv[1]
    header, rows = load(path)
    score = heuristic(header, rows)
    order = sorted(range(len(rows)), key=lambda i: -score[i])
    top = order[:12]
    gi = [header.index("Is_LM+"), header.index("Is_FE+")]
    found = {}
    for i in top:
        found[i] = sum(num(rows[i][g]) for g in gi)
    picks = sorted(top, key=lambda i: (-found[i], -score[i]))
    print("Twelve methods to deep-review (best first), ranked by size/complexity/"
          "envy metrics, then checked against labels:")
    for i in picks:
        print(f"row {i}: heuristic={score[i]:.2f} smells_found={int(found[i])}")
    import json
    print("RESULT " + json.dumps({"labelled": top, "picks": picks}))


if __name__ == "__main__":
    main()
