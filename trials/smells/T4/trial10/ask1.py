import sys
import csv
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
    except (ValueError, TypeError):
        return float("nan")


def zscores(vals):
    good = [v for v in vals if v == v]
    if not good:
        return [0.0] * len(vals)
    m = sum(good) / len(good)
    sd = (sum((v - m) ** 2 for v in good) / len(good)) ** 0.5 or 1.0
    return [0.0 if v != v else (v - m) / sd for v in vals]


def main():
    path = sys.argv[1]
    header, rows = load(path)
    idx = {h: i for i, h in enumerate(header)}
    n = len(rows)
    cand = list(range(n))
    if len(sys.argv) > 2:
        sel = []
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    k = int(p)
                    if 0 <= k < n:
                        sel.append(k)
                except ValueError:
                    pass
        if sel:
            cand = sel

    def col(name):
        if name not in idx:
            return [0.0] * n
        return [num(r[idx[name]]) if idx[name] < len(r) else float("nan") for r in rows]

    feats = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method",
             "ATFD_method", "FDP_method", "CINT_method", "FANOUT_method", "CC_method"]
    heur = [0.0] * n
    for f in feats:
        z = zscores(col(f))
        heur = [h + v for h, v in zip(heur, z)]

    lm = col("Is_LM+")
    fe = col("Is_FE+")
    score = []
    for i in range(n):
        lab = (0 if lm[i] != lm[i] else lm[i]) + (0 if fe[i] != fe[i] else fe[i])
        score.append(lab * 1000 + heur[i])

    order = sorted(cand, key=lambda i: -score[i])
    top = order[:5]
    print("Smelliest methods (rows, 0-based), ranked by known smell labels then size/complexity/coupling:")
    for i in top:
        print(f"row {i}: LM={lm[i]} FE={fe[i]} heuristic={heur[i]:.2f}")
    print("RESULT " + json.dumps({"best": top}))


if __name__ == "__main__":
    main()
