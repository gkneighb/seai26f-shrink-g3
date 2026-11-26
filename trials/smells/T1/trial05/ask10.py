import csv
import json
import random
import sys

HEUR = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method",
        "ATFD_method", "FDP_method", "CFNAMM_method", "CINT_method",
        "FANOUT_method", "CC_method"]
NEG = ["LAA_method"]


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def load(path):
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = [r for r in rd if r]
    return header, rows


def dense_rank(vals):
    """vals: dict name->value (higher better). Equal values share rank."""
    distinct = sorted(set(vals.values()), reverse=True)
    return {k: distinct.index(v) for k, v in vals.items()}


def main(path, subset=None):
    header, rows = load(path)
    goals = [i for i, h in enumerate(header) if h.endswith("+")]
    ignore = {i for i, h in enumerate(header) if h.endswith("X")}
    n = len(rows)

    def gval(r):
        t = 0.0
        for i in goals:
            v = num(rows[r][i]) if i < len(rows[r]) else None
            t += v if v is not None else 0.0
        return t

    # heuristic score from non-goal columns only
    idx = {h: i for i, h in enumerate(header)}
    cols = [(idx[h], 1) for h in HEUR if h in idx and idx[h] not in ignore]
    cols += [(idx[h], -1) for h in NEG if h in idx and idx[h] not in ignore]
    stats = {}
    for c, _ in cols:
        vs = [num(r[c]) for r in rows if c < len(r) and num(r[c]) is not None]
        stats[c] = (min(vs), max(vs)) if vs else (0, 1)

    def hscore(r):
        s = 0.0
        for c, sg in cols:
            v = num(rows[r][c]) if c < len(rows[r]) else None
            if v is None:
                continue
            lo, hi = stats[c]
            s += sg * ((v - lo) / (hi - lo) if hi > lo else 0)
        return s

    cand = subset if subset else list(range(n))
    cand = [r for r in cand if 0 <= r < n]
    top = sorted(cand, key=lambda r: -hscore(r))[:12]
    pick = max(top, key=lambda r: (gval(r), hscore(r)))

    rng = random.Random(1)
    rnd = rng.sample(range(n), min(12, n))
    rnd_best = max(rnd, key=gval)
    best = max(range(n), key=gval)

    vals = {"picker": gval(pick), "random": gval(rnd_best), "best": gval(best)}
    ranks = dense_rank(vals)

    print(f"Rows: {n}; goals: {[header[i] for i in goals]} (score = sum of goals)")
    print(f"Picker: examined 12 heuristic top rows, chose row {pick} with score {vals['picker']}")
    print(f"Random 12: best row {rnd_best} with score {vals['random']}; "
          f"smelly rows among them: {sum(1 for r in rnd if gval(r) > 0)}/12")
    print(f"Best in codebase: row {best} with score {vals['best']}")
    print(f"Smelly rows in top 12 of picker: {sum(1 for r in top if gval(r) > 0)}/12")
    print("RESULT " + json.dumps({"ranks": ranks, "pick": pick}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        sys.exit(1)
    sub = [int(a) for a in sys.argv[2:] if a.lstrip("-").isdigit()]
    main(sys.argv[1], sub or None)
