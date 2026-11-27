import sys, json
from ezr import csv, Tbl, Tree, keysort, the


def main(path):
    src = list(csv(path))
    header, rows = src[0], src[1:]
    ycols = [i for i, n in enumerate(header) if n.endswith(("+", "-"))]
    truth = {}
    masked = []
    for r in rows:
        r = list(r)
        key = tuple(r[i] for i, n in enumerate(header)
                    if i not in ycols and not n.endswith("X"))
        truth.setdefault(key, [r[i] for i in ycols])
        for i in ycols:
            r[i] = "?"
        masked.append(r)

    tbl = Tbl([header] + masked)
    xs = [c.at for c in tbl.cols.x]
    tbl.model = lambda x, ny: truth[tuple(x)]
    # model keys must match: x list is built from cols.x only
    truth.clear()
    for r, orig in zip(masked, rows):
        truth.setdefault(tuple(r[a] for a in xs), [orig[i] for i in ycols])

    cap = 8
    lab = tbl.acquirer(cap)
    ids = {id(r): i for i, r in enumerate(tbl.rows)}
    labelled = [ids[id(r)] for r in lab]
    picks = list(labelled)  # best first

    t = Tree(tbl, lab)
    labset = {id(r) for r in lab}
    rest = [r for r in tbl.rows if id(r) not in labset]
    rest = keysort(rest, lambda r: t.leaf(tbl, r))
    for r in rest[:12 - len(picks)]:
        picks.append(ids[id(r)])
    picks = picks[:12]

    print("Looked at the goals of %d plans; recommending these %d plans "
          "for full cost review (best first): %s"
          % (len(labelled), len(picks), picks))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1])
