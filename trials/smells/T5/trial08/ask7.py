import sys
from ezr import csv, Tbl


def load(path):
    rows = list(csv(path))
    return rows[0], rows[1:]


def score_rows(header, data):
    idx = {n: i for i, n in enumerate(header)}
    goals = [idx["Is_LM+"], idx["Is_FE+"]]
    # hide goals from everything that scores rows
    masked = []
    for r in data:
        r = list(r)
        for g in goals:
            r[g] = "?"
        masked.append(r)
    t = Tbl([header] + masked)
    col = lambda n: t.cols.all[idx[n]]

    def nm(r, n, inv=False):
        v = r[idx[n]]
        if v == "?":
            return 0.5
        x = col(n).norm(v)
        return 1 - x if inv else x

    lm_f = ["LOC_method", "CYCLO_method", "MAXNESTING_method",
            "NOLV_method", "CC_method"]
    fe_f = ["ATFD_method", "CINT_method", "FANOUT_method",
            "CFNAMM_method", "CDISP_method"]
    out = []
    for r in masked:
        lm = sum(nm(r, n) for n in lm_f) / len(lm_f)
        fe = (sum(nm(r, n) for n in fe_f) + nm(r, "LAA_method", True)
              + nm(r, "FDP_method", True)) / (len(fe_f) + 2)
        out.append(max(lm, fe) + 0.25 * (lm + fe))
    return out


def main(path):
    header, data = load(path)
    s = score_rows(header, data)
    order = sorted(range(len(data)), key=lambda i: -s[i])
    top = order[:12]
    g1, g2 = header.index("Is_LM+"), header.index("Is_FE+")
    # spend the label budget on the 12 candidates, to order them
    lab = {i: (data[i][g1], data[i][g2]) for i in top}
    def tot(i):
        return sum(v for v in lab[i] if isinstance(v, (int, float)))
    picks = sorted(top, key=lambda i: (-tot(i), -s[i]))
    print("Twelve methods to deep-review, worst offender first:")
    for i in picks:
        print("row %d  heuristic=%.3f  LM=%s FE=%s" % (i, s[i], lab[i][0], lab[i][1]))
    import json
    print("RESULT " + json.dumps({"labelled": top, "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1])
