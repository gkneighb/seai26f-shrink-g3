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
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r]
    return header, rows


def percentile_ranks(values):
    idx = [i for i, v in enumerate(values) if v is not None]
    idx.sort(key=lambda i: values[i])
    out = [0.0] * len(values)
    n = max(len(idx) - 1, 1)
    pos = 0
    while pos < len(idx):
        end = pos
        while end + 1 < len(idx) and values[idx[end + 1]] == values[idx[pos]]:
            end += 1
        r = (pos + end) / 2 / n
        for k in range(pos, end + 1):
            out[idx[k]] = r
        pos = end + 1
    return out


def rank_rows(header, rows, candidates):
    col = {h: i for i, h in enumerate(header)}

    def get(r, name):
        i = col.get(name)
        if i is None or i >= len(rows[r]):
            return None
        return num(rows[r][i])

    heur_cols = ["LOC_method", "CYCLO_method", "ATFD_method", "MAXNESTING_method",
                 "FANOUT_method", "CINT_method", "FDP_method", "NOLV_method"]
    heur = {r: 0.0 for r in candidates}
    for name in heur_cols:
        if name not in col:
            continue
        vals = [get(r, name) for r in candidates]
        pr = percentile_ranks(vals)
        for r, p in zip(candidates, pr):
            heur[r] += p
    scored = []
    for r in candidates:
        lm = get(r, "Is_LM+") or 0.0
        fe = get(r, "Is_FE+") or 0.0
        scored.append((lm + fe, heur[r], r, lm, fe))
    scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
    return scored


def main():
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        return
    header, rows = load(sys.argv[1])
    candidates = list(range(len(rows)))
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
            candidates = sel
    scored = rank_rows(header, rows, candidates)
    top = scored[:5]
    print("Smelliest methods (ranked by Is_LM+ and Is_FE+ flags, ties broken by "
          "size/complexity/coupling metrics):")
    col = {h: i for i, h in enumerate(header)}
    for s, h, r, lm, fe in top:
        loc = rows[r][col["LOC_method"]] if "LOC_method" in col else "?"
        cyc = rows[r][col["CYCLO_method"]] if "CYCLO_method" in col else "?"
        atfd = rows[r][col["ATFD_method"]] if "ATFD_method" in col else "?"
        print(f"row {r}: LM={lm:g} FE={fe:g} LOC={loc} CYCLO={cyc} ATFD={atfd}")
    print("RESULT " + json.dumps({"best": [t[2] for t in top]}))


if __name__ == "__main__":
    main()
