import sys, json
from ezr import Tbl, csv, the, srand


def main(file):
    srand(the.seed)
    tbl = Tbl(csv(file))
    index = {id(r): i for i, r in enumerate(tbl.rows)}
    lab = tbl.acquirer(12)[:12]
    picks = [index[id(r)] for r in lab]
    print("Send these %d plans (best first) for full cost review:" % len(picks))
    for p in picks:
        print("  row", p)
    print("RESULT " + json.dumps({"labelled": picks, "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1])
