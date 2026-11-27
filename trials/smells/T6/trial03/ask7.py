import sys, json
from ezr import Tbl, Tree, csv, srand, the, keysort


def load(path):
    src = list(csv(path))
    header, rows = src[0], src[1:]
    true = [list(r) for r in rows]
    hidden = [list(r) for r in rows]
    ys = Tbl([header]).cols.y
    for r in hidden:
        for y in ys:
            r[y.at] = "?"
    return header, true, hidden


def run(path, k=12):
    srand(the.seed)
    header, true, hidden = load(path)
    h = Tbl([header] + hidden)
    idx = {id(r): i for i, r in enumerate(h.rows)}
    looked = []
    ys = h.cols.y

    def label(row):
        i = idx[id(row)]
        if i not in looked:
            looked.append(i)
        for y in ys:
            row[y.at] = y.add(true[i][y.at])
        return row

    h.label = label
    h.model = True
    lab = h.acquirer(min(k, len(h.rows)))
    lab = [r for r in lab if all(isinstance(r[y.at], (int, float)) for y in ys)]
    labset = {id(r) for r in lab}
    best_lab = lab[0] if lab else None
    picks = [idx[id(r)] for r in lab[:4]]
    if len(lab) >= 2:
        t = Tree(h, lab)
        pred = lambda r: t.leaf(h, r)
    else:
        pred = lambda r: 0
    rest = [r for r in h.rows if id(r) not in labset]
    def key(r):
        d = h.distx(r, best_lab) if best_lab is not None else 0
        return (pred(r), d)
    rest = keysort(rest, key)
    for r in rest:
        if len(picks) >= k:
            break
        picks.append(idx[id(r)])
    return looked, picks[:k]


def main(argv):
    looked, picks = run(argv[1])
    print("Deep-review these %d methods (row numbers, best first):" % len(picks))
    print(", ".join(str(p) for p in picks))
    print("(looked at goals of %d rows)" % len(looked))
    print("RESULT " + json.dumps({"labelled": looked, "picks": picks}))


if __name__ == "__main__":
    main(sys.argv)
