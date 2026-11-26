import sys, json
from ezr import Tbl, csv, keysort


def main(path):
    tbl = Tbl(csv(path))
    index = {id(r): i for i, r in enumerate(tbl.rows)}
    lab = tbl.acquirer(12)[:12]
    ids = [index[id(r)] for r in lab]
    print("Send these %d plans for cost review (best first): %s" % (len(ids), ids))
    print("RESULT " + json.dumps({"labelled": ids, "picks": ids}))


if __name__ == "__main__":
    main(sys.argv[1])
