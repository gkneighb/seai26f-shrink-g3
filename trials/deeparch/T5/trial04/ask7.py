import sys, json
from ezr import csv, Tbl, the, srand


def load(path):
    rows = list(csv(path))
    return rows[0], rows[1:]


def main(path):
    header, data = load(path)
    tbl0 = Tbl([header])
    ys = [c.at for c in tbl0.cols.y]
    xs = [c.at for c in tbl0.cols.x]
    truth = {}
    masked = []
    for i, r in enumerate(data):
        key = tuple(r[a] for a in xs)
        truth.setdefault(key, []).append((i, [r[a] for a in ys]))
        m = list(r)
        for a in ys:
            m[a] = "?"
        masked.append(m)
    tbl = Tbl([header] + masked)
    index = {id(r): i for i, r in enumerate(tbl.rows)}
    looked = []

    def model(x, ny):
        lst = truth[tuple(x)]
        i, g = lst.pop(0)
        looked.append(i)
        return g

    tbl.model = model
    srand(the.seed)
    lab = tbl.acquirer(12)
    picks = [index[id(r)] for r in lab]
    labelled = sorted(set(looked))
    print("Recommended training runs (best first, by row number):", picks)
    print("Goal values were looked at for %d rows." % len(labelled))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1])
