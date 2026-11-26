import sys, json
from ezr import Tbl, csv


def main(path, picks=None):
    t = Tbl(csv(path))
    index = {id(r): i for i, r in enumerate(t.rows)}
    looked = []
    orig = t.disty

    def spy(row):
        k = index.get(id(row))
        if k is not None and k not in looked:
            looked.append(k)
        return orig(row)

    t.disty = spy
    lab = t.acquirer(12)
    chosen = [index[id(r)] for r in lab][:12]
    print("Twelve training runs to launch (best guess first):")
    names = t.cols.names
    for k in chosen:
        print("row", k, {n: t.rows[k][j] for j, n in enumerate(names)
                         if j != t.cols.y[0].at})
    print("RESULT " + json.dumps({"labelled": looked, "picks": chosen}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
