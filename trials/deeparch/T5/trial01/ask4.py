import sys
import json
from ezr import csv, Tbl, Tree


def stream_flags(header, data, warm=12, every=4):
    seen, flagged = [], []
    tbl = tree = None
    thr = None
    last = -10**9
    ycol = len(header) - 1
    for i, row in enumerate(data):
        if len(seen) >= warm:
            if tbl is None or len(seen) - last >= every:
                tbl = Tbl([header] + [list(r) for r in seen])
                tree = Tree(tbl, tbl.rows)
                preds = sorted(tree.leaf(tbl, r) for r in tbl.rows)
                thr = preds[len(preds) // 4]
                last = len(seen)
            if tree.leaf(tbl, row) <= thr:
                flagged.append(i)
        if row[ycol] != "?":
            seen.append(row)
    return flagged


def main(path):
    rows = list(csv(path))
    header, data = rows[0], rows[1:]
    flagged = stream_flags(header, data)
    print("Flagged %d of %d arriving configs as likely cheap (best quarter)."
          % (len(flagged), len(data)))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main(sys.argv[1])
