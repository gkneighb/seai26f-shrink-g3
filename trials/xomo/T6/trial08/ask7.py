import sys, json
from ezr import Tbl, csv, srand, the

BUDGET = 12


def main(path):
    srand(the.seed)
    t = Tbl(csv(path))
    rows = t.rows
    idx = {id(r): i for i, r in enumerate(rows)}
    looked = set()
    orig = Tbl.disty

    def counted(row):
        looked.add(id(row))
        if any(row[c.at] == "?" for c in t.cols.y):
            return float("inf")
        return orig(t, row)

    t.disty = counted
    lab = t.acquirer(BUDGET)
    lab = lab[:BUDGET]
    picks = [idx[id(r)] for r in lab]
    labelled = sorted(idx[i] for i in looked)
    print("Send these %d plans for review, best first: %s" % (len(picks), picks))
    print("Chosen by active learning over the inputs, looking at the goals of only %d rows." % len(labelled))
    return {"labelled": labelled, "picks": picks}


if __name__ == "__main__":
    res = main(sys.argv[1])
    print("RESULT " + json.dumps(res))
