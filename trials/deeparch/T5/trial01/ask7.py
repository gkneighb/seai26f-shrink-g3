import sys
from ezr import csv, Tbl, the, srand

LABELLED = {}
IDX = {}
TRUTH = {}


def patched_label(self, row):
    i = IDX[id(row)]
    if i not in LABELLED:
        if len(LABELLED) >= 12:
            raise RuntimeError("label budget exceeded")
        LABELLED[i] = TRUTH[i]
    for j, y in enumerate(self.cols.y):
        row[y.at] = y.add(TRUTH[i][j])
    return row


def main(path):
    srand(the.seed)
    the.budget = 12
    src = list(csv(path))
    header, data = src[0], src[1:]
    tbl_tmp_cols = Tbl([header]).cols
    ys = [c.at for c in tbl_tmp_cols.y]
    rows = []
    for i, r in enumerate(data):
        TRUTH[i] = [r[a] for a in ys]
        r = list(r)
        for a in ys:
            r[a] = "?"
        rows.append(r)
    tbl = Tbl([header] + rows)
    for i, r in enumerate(tbl.rows):
        IDX[id(r)] = i
    tbl.model = True  # enables on-demand labelling in disty
    Tbl.label = patched_label
    lab = tbl.acquirer(12)
    picks = sorted(LABELLED, key=lambda i: LABELLED[i][0])
    print("Twelve runs to buy (best first), with their bills:")
    for i in picks:
        print("  row", i, "bill", LABELLED[i][0])
    import json
    print("RESULT " + json.dumps({"labelled": sorted(LABELLED),
                                  "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1])
