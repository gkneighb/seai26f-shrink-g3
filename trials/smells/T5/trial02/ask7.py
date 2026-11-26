import sys
from ezr import *


def load(path):
    rows = list(csv(path))
    return rows[0], rows[1:]


def main(path):
    header, data = load(path)
    ycols = [i for i, n in enumerate(header) if n.endswith(("+", "-"))]
    truth = [[r[i] for i in ycols] for r in data]
    hidden = []
    for r in data:
        r = list(r)
        for i in ycols:
            r[i] = "?"
        hidden.append(r)
    tbl = Tbl([header] + hidden)
    xat = [c.at for c in tbl.cols.x]
    pending = {}
    for idx, r in enumerate(tbl.rows):
        pending.setdefault(tuple(r[a] for a in xat), []).append(idx)
    labelled = []

    def model(xs, ny):
        idx = pending[tuple(xs)].pop(0)
        labelled.append(idx)
        return truth[idx]

    tbl.model = model
    lab = tbl.acquirer(12)
    pos = {id(r): i for i, r in enumerate(tbl.rows)}
    labset = {id(r) for r in lab}
    tree = Tree(tbl, lab)
    good = [r for r in lab if any(r[a] not in ("?", 0) and r[a] > 0
                                  for a in ycols)]
    good = keysort(good, tbl.Y())
    rest = [r for r in tbl.rows if id(r) not in labset]
    best = good[0] if good else lab[0]
    rest = keysort(rest, lambda r: (round(tree.leaf(tbl, r), 6),
                                    tbl.distx(r, best)))
    others = [r for r in lab if r not in good]
    picks = (good + rest + others)[:12]
    pick_idx = [pos[id(r)] for r in picks]
    print("Review these rows (best first):", pick_idx)
    print("RESULT " + json.dumps({"labelled": sorted(set(labelled)),
                                  "picks": pick_idx}))


if __name__ == "__main__":
    main(sys.argv[1])
