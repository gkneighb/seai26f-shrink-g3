import sys, json
import ezr
from ezr import Tbl, csv, the


def main(path):
    src = list(csv(path))
    header, rows = src[0], [list(r) for r in src[1:]]
    ycols = [i for i, n in enumerate(header) if n.endswith(("+", "-"))]
    truth = {}
    for k, r in enumerate(rows):
        truth[k] = [r[i] for i in ycols]
        for i in ycols:
            r[i] = "?"
    tbl = Tbl([header] + rows)
    idmap = {id(r): k for k, r in enumerate(tbl.rows)}
    looked = []

    def label(self, row):
        k = idmap[id(row)]
        if k not in looked:
            looked.append(k)
        for j, y in enumerate(self.cols.y):
            row[y.at] = y.add(truth[k][j])
        return row

    Tbl.label = label
    tbl.model = True
    cap = 12
    the.budget = cap
    lab = tbl.acquirer(cap)
    lab = lab[:cap]
    picks = [idmap[id(r)] for r in lab]
    print("labelled %d rows; best setup is row %d" % (len(looked), picks[0] if picks else -1))
    for k in picks:
        print("row", k, "goals", truth[k])
    print("RESULT " + json.dumps({"labelled": looked, "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1])
