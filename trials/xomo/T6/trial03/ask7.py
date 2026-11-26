import sys
import json
from ezr import Tbl, csv, show


def build(path, only=None):
    rows = list(csv(path))
    names, data = rows[0], rows[1:]
    probe = Tbl([names])
    ys = [y.at for y in probe.cols.y]
    truth, hidden, ix = {}, [], {}
    for i, r in enumerate(data):
        if only is not None and i not in only:
            continue
        vals = [r[a] for a in ys]
        if any(v == "?" for v in vals):
            continue
        truth[i] = vals
        r = list(r)
        for a in ys:
            r[a] = "?"
        hidden.append(r)
        ix[id(r)] = i
    tbl = Tbl([names] + hidden)
    return tbl, truth, ix


def choose(path, only=None, budget=12):
    tbl, truth, ix = build(path, only)
    looked = []

    def label(row):
        i = ix[id(row)]
        if i not in looked:
            looked.append(i)
        for j, y in enumerate(tbl.cols.y):
            row[y.at] = y.add(truth[i][j])
        return row

    tbl.label = label
    tbl.model = True
    lab = tbl.acquirer(budget)
    lab = lab[:budget]
    picks = [ix[id(r)] for r in lab]
    return picks, looked


def main(argv):
    only = set(int(a) for a in argv[2:]) if len(argv) > 2 else None
    picks, looked = choose(argv[1], only)
    print("Send these %d plans for full cost review (best first):" % len(picks))
    print(" ".join(str(i) for i in picks))
    print("Chosen by active learning: only %d plans had their goals examined." % len(looked))
    print("RESULT " + json.dumps({"labelled": looked, "picks": picks}))


if __name__ == "__main__":
    main(sys.argv)
