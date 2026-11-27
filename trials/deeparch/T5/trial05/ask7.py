import sys, json
import ezr


def load(path):
    rows = list(ezr.csv(path))
    return rows[0], rows[1:]


def main(path):
    header, truth = load(path)
    ys = [i for i, n in enumerate(header) if n.endswith(("+", "-"))]
    hidden = []
    for r in truth:
        h = list(r)
        for a in ys:
            h[a] = "?"
        hidden.append(h)

    tbl = ezr.Tbl([header] + hidden)
    xat = [c.at for c in tbl.cols.x]
    index = {id(r): i for i, r in enumerate(tbl.rows)}
    bykey = {}
    for i, r in enumerate(truth):
        bykey.setdefault(tuple(r[a] for a in xat), []).append(i)

    labelled = []

    def model(xs, ny):
        idxs = bykey[tuple(xs)]
        pick = next((i for i in idxs if i not in labelled), idxs[0])
        if pick not in labelled:
            labelled.append(pick)
        return [truth[pick][a] for a in ys]

    tbl.model = model
    ezr.the.budget = 12
    lab = tbl.acquirer(12)
    lab = lab[:12]
    picks = [index[id(r)] for r in lab]
    # keep only rows actually labelled
    picks = [p for p in picks if p in labelled]
    for p in picks:
        print("row", p, "bill", truth[p][ys[0]])
    print("RESULT " + json.dumps({"labelled": labelled[:12], "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1])
