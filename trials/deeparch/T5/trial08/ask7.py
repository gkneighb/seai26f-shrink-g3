import sys
import json
from ezr import Tbl, csv, the, srand


def main(path):
    src = list(csv(path))
    header, data = src[0], src[1:]
    tbl = Tbl([header])
    ycols = tbl.cols.y
    truth = [[r[c.at] for c in ycols] for r in data]
    pos = {}
    for i, r in enumerate(data):
        row = list(r)
        for c in ycols:
            row[c.at] = "?"
        pos[id(row)] = i
        tbl.add(row)

    labelled = []

    def label(self, row):
        i = pos[id(row)]
        if i not in labelled:
            labelled.append(i)
        for j, y in enumerate(self.cols.y):
            row[y.at] = y.add(truth[i][j])
        return row

    Tbl.label = label
    tbl.model = lambda x, n: None

    srand(the.seed)
    lab = tbl.acquirer(12)
    picks = [pos[id(r)] for r in lab]
    picks = picks[:12]
    labelled = labelled[:12]
    print("Recommended runs (best first):", picks)
    for i in picks:
        print(i, truth[i])
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1])
