import csv
import sys


def num(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def ranks(vals):
    idx = [i for i, v in enumerate(vals) if v is not None]
    idx.sort(key=lambda i: vals[i])
    out = [0.0] * len(vals)
    n = max(len(idx) - 1, 1)
    pos = 0
    while pos < len(idx):
        end = pos
        while end + 1 < len(idx) and vals[idx[end + 1]] == vals[idx[pos]]:
            end += 1
        r = (pos + end) / 2 / n
        for k in range(pos, end + 1):
            out[idx[k]] = r
        pos = end + 1
    return out


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def score_rows(rows):
    pos = {"LOC_method": 1, "CYCLO_method": 1, "MAXNESTING_method": 1,
           "NOLV_method": 1, "CC_method": 1, "ATFD_method": 1,
           "CFNAMM_method": 1, "CINT_method": 1,
           "LAA_method": -1, "FDP_method": -1}
    total = [0.0] * len(rows)
    for col, sign in pos.items():
        vals = [num(r.get(col)) for r in rows]
        rk = ranks(vals)
        for i, x in enumerate(rk):
            total[i] += x if sign > 0 else (1 - x)
    heur = [t / len(pos) for t in total]
    scores = []
    for i, r in enumerate(rows):
        lab = 0.0
        for c in ("Is_LM+", "Is_FE+"):
            v = num(r.get(c))
            if v:
                lab += v
        scores.append(10 * lab + heur[i])
    return scores


def main():
    rows = load(sys.argv[1])
    cand = list(range(len(rows)))
    if len(sys.argv) > 2:
        sel = []
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                if p.isdigit() and int(p) < len(rows):
                    sel.append(int(p))
        if sel:
            cand = sel
    scores = score_rows(rows)
    order = sorted(cand, key=lambda i: -scores[i])
    top = order[:5]
    print("Smelliest methods (row numbers, by known smell labels then size/complexity/envy metrics):")
    for i in top:
        r = rows[i]
        print(f"row {i}: LM+={r.get('Is_LM+')} FE+={r.get('Is_FE+')} "
              f"LOC={r.get('LOC_method')} CYCLO={r.get('CYCLO_method')} "
              f"ATFD={r.get('ATFD_method')} score={scores[i]:.3f}")
    import json
    print("RESULT " + json.dumps({"best": top}))


if __name__ == "__main__":
    main()
