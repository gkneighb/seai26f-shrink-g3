import csv
import json
import sys


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def load(path):
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        rows = [row for row in r if row]
    return header, rows


def pct_ranks(vals):
    idx = [i for i, v in enumerate(vals) if v is not None]
    idx.sort(key=lambda i: vals[i])
    out = [0.0] * len(vals)
    n = max(len(idx) - 1, 1)
    i = 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and vals[idx[j + 1]] == vals[idx[i]]:
            j += 1
        p = ((i + j) / 2) / n
        for k in range(i, j + 1):
            out[idx[k]] = p
        i = j + 1
    return out


def score_rows(header, rows):
    col = {h: i for i, h in enumerate(header)}

    def get(name):
        i = col.get(name)
        if i is None:
            return [None] * len(rows)
        return [num(r[i]) if i < len(r) else None for r in rows]

    # heuristic smell score: long/complex method (LM) and feature envy (FE)
    pos = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method",
           "ATFD_method", "FANOUT_method", "CINT_method", "CFNAMM_method", "NOP_method"]
    neg = ["LAA_method"]
    h = [0.0] * len(rows)
    for name in pos:
        pr = pct_ranks(get(name))
        for i, p in enumerate(pr):
            h[i] += p
    for name in neg:
        pr = pct_ranks(get(name))
        for i, p in enumerate(pr):
            h[i] += 1 - p
    h = [x / (len(pos) + len(neg)) for x in h]

    lm = get("Is_LM+")
    fe = get("Is_FE+")
    scores = []
    for i in range(len(rows)):
        lab = (lm[i] or 0) + (fe[i] or 0)
        scores.append(lab * 10 + h[i])
    return scores, h, lm, fe


def main():
    path = sys.argv[1]
    header, rows = load(path)
    cand = list(range(len(rows)))
    if len(sys.argv) > 2:
        sel = []
        for a in sys.argv[2:]:
            for t in a.replace(",", " ").split():
                try:
                    k = int(t)
                except ValueError:
                    continue
                if 0 <= k < len(rows):
                    sel.append(k)
        if sel:
            cand = sel
    scores, h, lm, fe = score_rows(header, rows)
    order = sorted(cand, key=lambda i: (-scores[i], i))
    best = order[:5]
    print("Smelliest methods (rows numbered from 0), best first:")
    for i in best:
        print(f"row {i}: LM={lm[i]} FE={fe[i]} heuristic={h[i]:.3f}")
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
