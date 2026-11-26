import sys, json
from ezr import Tbl, Tree, csv, keysort, the


def main(path):
    tbl = Tbl(csv(path))
    index = {id(r): k for k, r in enumerate(tbl.rows)}
    nlab = min(8, len(tbl.rows))
    lab = tbl.acquirer(nlab)[:nlab]          # best first; only these are labelled
    labelled = [index[id(r)] for r in lab]
    keep = lab[:4]
    seen = {id(r) for r in lab}
    rest = [r for r in tbl.rows if id(r) not in seen]
    t = Tree(tbl, lab)
    ranked = keysort(rest, lambda r: t.leaf(tbl, r))
    picks_rows = keep + ranked[:max(0, 12 - len(keep))]
    picks = [index[id(r)] for r in picks_rows][:12]
    print("Send these %d plans for full cost review (best first):" % len(picks))
    print(", ".join(map(str, picks)))
    print("Goals were looked at for %d rows: %s" % (len(labelled), labelled))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1])
