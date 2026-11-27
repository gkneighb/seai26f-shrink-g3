import sys, json
from ezr import Tbl, csv, some


def load(path):
    return Tbl(csv(path))


def guess(t, row, lab, k=7):
    ds = sorted(((t.distx(row, r), j) for j, r in enumerate(lab)),
                key=lambda p: p[0])[:k]
    out = {}
    for y in t.cols.y:
        ws = [(1.0 / (d + 0.05), lab[j][y.at]) for d, j in ds]
        tot = sum(w for w, _ in ws)
        out[y.name] = sum(w * v for w, v in ws) / tot if tot else 0.0
    return out


def main(argv):
    t = load(argv[1])
    ys = t.cols.y
    unl, lab = [], []
    for i, r in enumerate(t.rows):
        if all(r[y.at] == "?" for y in ys):
            unl.append(i)
        elif all(r[y.at] != "?" for y in ys):
            lab.append(r)
    if len(lab) > 1000:
        lab = some(lab, 1000)
    guesses = {}
    for i in unl:
        if lab:
            g = guess(t, t.rows[i], lab)
        else:
            g = {y.name: 0.0 for y in ys}
        guesses[str(i)] = {k: round(v, 4) for k, v in g.items()}
        lm = g.get("Is_LM+", 0)
        fe = g.get("Is_FE+", 0)
        if lm >= 0.5 and fe >= 0.5:
            verdict = "both long method and feature envy"
        elif lm >= 0.5:
            verdict = "long method"
        elif fe >= 0.5:
            verdict = "feature envy"
        else:
            verdict = "probably neither"
        print("row %d: Is_LM+ %.2f, Is_FE+ %.2f -> %s" % (i, lm, fe, verdict))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv)
