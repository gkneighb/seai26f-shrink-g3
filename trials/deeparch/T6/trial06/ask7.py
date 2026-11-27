import sys, json
from ezr import Tbl, Tree, csv, keysort

BUDGET = 12


def choose(path):
    t = Tbl(csv(path))
    rows = t.rows
    index = {id(r): k for k, r in enumerate(rows)}
    lab = t.acquirer(BUDGET)[:BUDGET]
    labelled = [index[id(r)] for r in lab]
    picks = list(labelled)  # already best first
    if len(picks) < BUDGET and len(rows) > len(picks):
        tree = Tree(t, lab)
        have = set(picks)
        rest = [r for k, r in enumerate(rows) if k not in have]
        rest = keysort(rest, lambda r: tree.leaf(t, r))
        for r in rest[:BUDGET - len(picks)]:
            picks.append(index[id(r)])
    return t, labelled, picks


def main(path, picks=None):
    t, labelled, chosen = choose(path)
    names = t.cols.names
    y = t.cols.y[0]
    print("Recommended %d training runs (best first), found by labelling "
          "%d rows with active learning:" % (len(chosen), len(labelled)))
    for k in chosen:
        r = t.rows[k]
        bill = r[y.at] if k in labelled else "not looked at"
        print("row", k, "bill", bill)
        print("   ", dict(zip(names[:-1], r[:-1])))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": chosen}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
