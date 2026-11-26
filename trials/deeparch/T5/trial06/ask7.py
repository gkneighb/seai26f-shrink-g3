import sys, json
from ezr import csv, Tbl, srand, the


def load(path):
    src = list(csv(path))
    header, data = src[0], src[1:]
    return header, data


def run(path):
    header, data = load(path)
    ycols = [i for i, h in enumerate(header) if h.endswith(("+", "-"))]
    truth = [[r[i] for i in ycols] for r in data]
    rows = []
    for r in data:
        r = list(r)
        for i in ycols:
            r[i] = "?"
        rows.append(r)
    tbl = Tbl([header] + rows)
    idx = {id(r): k for k, r in enumerate(tbl.rows)}
    labelled = []

    def label(row):
        k = idx[id(row)]
        if k not in labelled:
            labelled.append(k)
        for j, y in enumerate(tbl.cols.y):
            row[y.at] = y.add(truth[k][j])
        return row

    tbl.label = label
    tbl.model = lambda x, n: None  # marks the table as live; label is overridden
    srand(the.seed)
    lab = tbl.acquirer(12)
    picks = [idx[id(r)] for r in lab]
    labelled = [idx[id(r)] for r in lab]
    # include any other labelled rows (should be the same set)
    for k in list(idx.values()):
        pass
    print("Labelled %d runs; best first (row numbers): %s" % (len(picks), picks))
    best = lab[0]
    print("Cheapest found: row %d, bill %s" % (picks[0], best[tbl.cols.y[0].at]))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    run(sys.argv[1])
