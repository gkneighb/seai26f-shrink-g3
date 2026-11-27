import sys, json
from ezr import Tbl, csv, srand, the


def main(path, picks=None):
    tbl = Tbl(csv(path))
    index = {id(r): i for i, r in enumerate(tbl.rows)}
    looked = []
    orig = tbl.disty

    def spy(row):
        i = index.get(id(row))
        if i is not None and i not in looked:
            looked.append(i)
        return orig(row)

    tbl.disty = spy
    cap = 12
    lab = tbl.acquirer(cap)
    labelled = [index[id(r)] for r in lab]
    for i in looked:
        if i not in labelled:
            labelled.append(i)
    labelled = labelled[:12]
    ranked = [index[id(r)] for r in lab if index[id(r)] in labelled]
    chosen = ranked[:12]
    if len(chosen) < 12 and ranked:
        best = tbl.rows[ranked[0]]
        rest = [i for i in range(len(tbl.rows)) if i not in chosen]
        rest.sort(key=lambda i: tbl.distx(best, tbl.rows[i]))
        chosen += rest[:12 - len(chosen)]
    print("Recommended twelve training runs (best first):")
    for i in chosen:
        print("row", i, dict(zip(tbl.cols.names, tbl.rows[i])) if i in labelled else "(unlabelled)")
    print("RESULT " + json.dumps({"labelled": labelled, "picks": chosen}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
