import sys
import csv
import json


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


def column(rows, idx):
    return [num(r[idx]) if idx is not None and idx < len(r) else None for r in rows]


def normalize(vals):
    present = [v for v in vals if v is not None]
    if not present:
        return [0.0] * len(vals)
    lo, hi = min(present), max(present)
    span = (hi - lo) or 1.0
    return [0.0 if v is None else (v - lo) / span for v in vals]


def score_rows(header, rows):
    idx = {h: i for i, h in enumerate(header)}

    def col(name):
        return normalize(column(rows, idx.get(name)))

    loc, cyclo, nest, nolv = col("LOC_method"), col("CYCLO_method"), col("MAXNESTING_method"), col("NOLV_method")
    atfd, fdp, laa = col("ATFD_method"), col("FDP_method"), col("LAA_method")
    lm_lab = column(rows, idx.get("Is_LM+"))
    fe_lab = column(rows, idx.get("Is_FE+"))
    scores = []
    for i in range(len(rows)):
        lm_h = (loc[i] + cyclo[i] + nest[i] + 0.5 * nolv[i]) / 3.5
        fe_h = (atfd[i] + (1 - laa[i]) + (1 - fdp[i]) * 0.5) / 2.5
        heur = lm_h + fe_h
        labels = (lm_lab[i] or 0) + (fe_lab[i] or 0)
        scores.append(labels * 10 + heur)
    return scores, lm_lab, fe_lab


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    scores, lm, fe = score_rows(header, rows)
    cand = list(range(len(rows)))
    if len(sys.argv) > 2:
        sel = []
        for a in sys.argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    k = int(p)
                except ValueError:
                    continue
                if 0 <= k < len(rows):
                    sel.append(k)
        if sel:
            cand = sel
    cand.sort(key=lambda i: (-scores[i], i))
    best = cand[:5]
    idx = {h: i for i, h in enumerate(header)}
    print("Smelliest methods to review first (Long Method / Feature Envy):")
    for i in best:
        r = rows[i]

        def g(n):
            j = idx.get(n)
            return r[j] if j is not None and j < len(r) else "?"
        print(f"row {i}: LOC={g('LOC_method')} CYCLO={g('CYCLO_method')} "
              f"NEST={g('MAXNESTING_method')} ATFD={g('ATFD_method')} "
              f"LAA={g('LAA_method')} FDP={g('FDP_method')} "
              f"LM={g('Is_LM+')} FE={g('Is_FE+')} score={scores[i]:.3f}")
    print("RESULT " + json.dumps({"best": best}))


if __name__ == "__main__":
    main()
