import csv
import json
import random
import sys


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def load(path, subset):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    idx = list(range(len(rows)))
    if subset:
        idx = [i for i in subset if 0 <= i < len(rows)]
    return header, rows, idx


def goal_cols(header):
    return [i for i, h in enumerate(header) if h.endswith("+")]


def goal_score(row, gcols):
    s = 0.0
    for c in gcols:
        v = num(row[c]) if c < len(row) else None
        if v is None:
            return None
        s += v
    return s


def heuristic(header, rows, idx, gcols):
    pos = ["ATFD_method", "FDP_method", "LOC_method", "CYCLO_method",
           "MAXNESTING_method", "NOLV_method", "CFNAMM_method", "CINT_method",
           "FANOUT_method"]
    neg = ["LAA_method"]
    cols = {h: i for i, h in enumerate(header)}
    scores = {i: 0.0 for i in idx}
    for names, sign in ((pos, 1), (neg, -1)):
        for n in names:
            c = cols.get(n)
            if c is None:
                continue
            vals = [(num(rows[i][c]), i) for i in idx]
            vals = [(v, i) for v, i in vals if v is not None]
            if not vals:
                continue
            lo = min(v for v, _ in vals)
            hi = max(v for v, _ in vals)
            if hi == lo:
                continue
            for v, i in vals:
                scores[i] += sign * (v - lo) / (hi - lo)
    return scores


def main():
    if len(sys.argv) < 2:
        print("usage: script.py csv [rows]")
        return
    subset = []
    for a in sys.argv[2:]:
        try:
            subset.append(int(a))
        except ValueError:
            pass
    header, rows, idx = load(sys.argv[1], subset)
    gcols = goal_cols(header)
    truth = {}
    for i in idx:
        s = goal_score(rows[i], gcols)
        if s is not None:
            truth[i] = s
    idx = [i for i in idx if i in truth]
    if not idx:
        print("no usable rows")
        print("RESULT " + json.dumps({"ranks": {"picker": 0, "random": 0, "best": 0}, "pick": -1}))
        return

    # Picker: rank by heuristic on non-goal columns, inspect goals of top 12 only.
    h = heuristic(header, rows, idx, gcols)
    cand = sorted(idx, key=lambda i: -h[i])[:12]
    pick = max(cand, key=lambda i: (truth[i], h[i]))
    picker_val = truth[pick]

    rng = random.Random(0)
    rand_rows = rng.sample(idx, min(12, len(idx)))
    random_val = max(truth[i] for i in rand_rows)
    random_mean = sum(truth[i] for i in rand_rows) / len(rand_rows)

    best_row = max(idx, key=lambda i: truth[i])
    best_val = truth[best_row]

    vals = {"picker": picker_val, "random": random_val, "best": best_val}
    distinct = sorted(set(vals.values()), reverse=True)
    ranks = {k: distinct.index(v) for k, v in vals.items()}

    print("Goal score = Is_LM+ plus Is_FE+ (0 to 2, higher is better)")
    print(f"Rows considered: {len(idx)}")
    print(f"Picker (12 rows inspected, chose row {pick}): score {picker_val:g}")
    print(f"Random 12 rows: best score {random_val:g}, mean {random_mean:g}")
    print(f"Best in codebase (row {best_row}): score {best_val:g}")
    print(f"Smelly share of the whole set: {sum(1 for i in idx if truth[i] > 0) / len(idx):.1%}")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    main()
