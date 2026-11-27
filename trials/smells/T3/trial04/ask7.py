import sys, csv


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
        return 0.0


def ranks(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    out = [0.0] * len(vals)
    n = max(len(vals) - 1, 1)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2 / n
        for k in range(i, j + 1):
            out[order[k]] = avg
        i = j + 1
    return out


def heuristic(header, rows, cand):
    idx = {h: i for i, h in enumerate(header)}
    pos = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method",
           "ATFD_method", "FDP_method", "CINT_method", "FANOUT_method",
           "CFNAMM_method", "NOAV_method"]
    neg = ["LAA_method"]
    score = {r: 0.0 for r in cand}
    for c in pos + neg:
        if c not in idx:
            continue
        vals = [num(rows[r][idx[c]]) for r in cand]
        rk = ranks(vals)
        for r, v in zip(cand, rk):
            score[r] += (1 - v) if c in neg else v
    return score, idx


def main():
    header, rows = load(sys.argv[1])
    cand = list(range(len(rows)))
    if len(sys.argv) > 2:
        sel = []
        for a in sys.argv[2:]:
            for t in a.replace(",", " ").split():
                if t.isdigit() and int(t) < len(rows):
                    sel.append(int(t))
        if sel:
            cand = sel
    score, idx = heuristic(header, rows, cand)
    top = sorted(cand, key=lambda r: -score[r])[:12]
    lm, fe = idx["Is_LM+"], idx["Is_FE+"]
    actual = {r: num(rows[r][lm]) + num(rows[r][fe]) for r in top}
    picks = sorted(top, key=lambda r: (-actual[r], -score[r]))
    print("Review these methods (row numbers, best first):")
    for r in picks:
        print(f"row {r}: LM={rows[r][lm]} FE={rows[r][fe]} heuristic={score[r]:.2f}")
    import json
    print("RESULT " + json.dumps({"labelled": top, "picks": picks}))


if __name__ == "__main__":
    main()
