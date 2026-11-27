import sys, json
from ezr import Tbl, csv


def load_hidden(path):
    rows = list(csv(path))
    names = rows[0]
    gi = [i for i, n in enumerate(names) if n.endswith(("+", "-"))]
    body = []
    for r in rows[1:]:
        r = list(r)
        for g in gi:
            r[g] = "?"          # goals stay hidden
        body.append(r)
    return Tbl([names] + body)


LM = ["LOC_method", "CYCLO_method", "MAXNESTING_method", "NOLV_method",
      "CC_method"]
FE = ["ATFD_method", "FDP_method", "CFNAMM_method", "FANOUT_method",
      "CINT_method", "CDISP_method"]


def nv(t, names, row, n):
    if n not in names:
        return 0.0
    c = t.cols.all[names.index(n)]
    v = row[c.at]
    if v == "?" or isinstance(v, str):
        return 0.0
    return c.norm(float(v))


def heuristic(t, names, row):
    lm = sum(nv(t, names, row, n) for n in LM) / len(LM)
    fe = sum(nv(t, names, row, n) for n in FE) / len(FE)
    if "LAA_method" in names:
        fe += 0.3 * (1 - nv(t, names, row, "LAA_method"))
    return lm + fe


def main(argv):
    t = load_hidden(argv[1])
    names = t.cols.names
    idx = list(range(len(t.rows)))
    if len(argv) > 2:
        sel = []
        for a in argv[2:]:
            for p in a.replace(",", " ").split():
                try:
                    k = int(p)
                except ValueError:
                    continue
                if 0 <= k < len(t.rows):
                    sel.append(k)
        if sel:
            idx = sel
    ranked = sorted(idx, key=lambda k: -heuristic(t, names, t.rows[k]))
    picks = ranked[:12]
    print("Review these methods first (best first), chosen from code metrics "
          "only, no goal labels looked at:")
    print(" ".join(map(str, picks)))
    print("RESULT " + json.dumps({"labelled": [], "picks": picks}))


if __name__ == "__main__":
    main(sys.argv)
