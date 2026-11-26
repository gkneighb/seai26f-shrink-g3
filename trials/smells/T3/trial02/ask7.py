import sys
import csv
import json


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [x for x in r if x]
    return header, rows


def num(v):
    try:
        return float(v)
    except ValueError:
        return None


def pct(vals):
    # percentile rank in [0,1]; missing -> 0.5
    idx = [i for i, v in enumerate(vals) if v is not None]
    order = sorted(idx, key=lambda i: vals[i])
    out = [0.5] * len(vals)
    n = max(len(order) - 1, 1)
    for rank, i in enumerate(order):
        out[i] = rank / n
    return out


def heuristic(header, rows):
    col = {h: i for i, h in enumerate(header)}

    def get(name):
        i = col[name]
        return pct([num(r[i]) if i < len(r) else None for r in rows])

    loc, cyc, nest, nolv = (get(c) for c in
                            ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method"])
    atfd, laa, fdp = get("ATFD_method"), get("LAA_method"), get("FDP_method")
    scores = []
    for i in range(len(rows)):
        lm = (loc[i] + cyc[i] + nest[i] + nolv[i]) / 4
        fe = (atfd[i] + (1 - laa[i]) + (1 - fdp[i])) / 3
        scores.append(lm + fe)
    return scores


def main():
    header, rows = load(sys.argv[1])
    scores = heuristic(header, rows)
    order = sorted(range(len(rows)), key=lambda i: -scores[i])
    top = order[:12]
    gi = [header.index("Is_LM+"), header.index("Is_FE+")]
    goal = {}
    for i in top:
        goal[i] = sum(num(rows[i][g]) or 0 for g in gi)
    picks = sorted(top, key=lambda i: (-goal[i], -scores[i]))
    print("Review these methods (row numbers, worst first):")
    for i in picks:
        print(f"row {i}: heuristic={scores[i]:.2f} smells_found={goal[i]:.0f}")
    print("RESULT " + json.dumps({"labelled": top, "picks": picks}))


if __name__ == "__main__":
    main()
