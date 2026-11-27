import sys, json
from ezr import Tbl, csv, ranks, some, srand, the


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def main(path, picks=None):
    allrows = list(csv(path))
    header, data = allrows[0], allrows[1:]
    gi = header.index("Aws-theano-")
    keep = [i for i, r in enumerate(data) if isnum(r[gi])]
    t = Tbl([header] + [data[i] for i in keep])
    index = {id(r): keep[k] for k, r in enumerate(t.rows)}
    rows = t.rows
    trials = 20
    srand(the.seed)
    picker, rand_, pick = [], [], None
    for k in range(trials):
        lab = t.acquirer(12)
        b = min(lab, key=lambda r: r[gi])
        if k == 0:
            pick = index[id(b)]
        picker.append(b[gi])
        s = some(rows, 12)
        rand_.append(min(r[gi] for r in s))
    best_val = min(r[gi] for r in rows)
    best_row = min(rows, key=lambda r: r[gi])
    d = {"picker": picker, "random": rand_, "best": [best_val] * trials}
    out = ranks(d)["ranks"]
    med = lambda v: sorted(v)[len(v) // 2]
    print("Comparing bills (lower is better) over %d repeated trials:" % trials)
    for k in ("picker", "random", "best"):
        print("  %s: median bill %.4g, rank %d" % (k, med(d[k]), out[k]))
    print("Picker's chosen row: %d (bill %.4g); best row ever: %d (bill %.4g)" % (
        pick, data[pick][gi], index[id(best_row)], best_val))
    print("RESULT " + json.dumps({"ranks": {"picker": out["picker"],
                                            "random": out["random"],
                                            "best": out["best"]},
                                  "pick": pick}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
