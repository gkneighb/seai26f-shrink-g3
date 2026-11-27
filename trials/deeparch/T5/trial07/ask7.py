import sys, json
import ezr
from ezr import Tbl, srand, the


def load(path):
    rows = list(ezr.csv(path))
    return rows[0], rows[1:]


def main(path):
    header, data = load(path)
    cols = ezr.Cols(header)
    yat = [c.at for c in cols.y]
    truth = [[r[a] for a in yat] for r in data]
    masked = []
    for r in data:
        r = list(r)
        for a in yat:
            r[a] = "?"
        masked.append(r)

    pos = {id(r): i for i, r in enumerate(masked)}
    labelled = []

    def label(self, row):
        idx = pos[id(row)]
        if idx not in labelled:
            if len(labelled) >= 12:
                raise RuntimeError("label budget exceeded")
            labelled.append(idx)
        for j, y in enumerate(self.cols.y):
            row[y.at] = y.add(truth[idx][j])
        return row

    Tbl.label = label

    srand(the.seed)
    t = Tbl([header] + masked)
    t.model = lambda x, n: None  # makes disty request labels on demand
    lab = t.acquirer(12)
    lab = ezr.keysort(lab, t.Y())
    picks = [pos[id(r)] for r in lab][:12]

    print("Recommended runs (best first), by row number:")
    for p in picks:
        print(p, [data[p][a] for a in yat])
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1])
