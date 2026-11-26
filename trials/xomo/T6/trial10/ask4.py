import sys, json
from ezr import Tbl, csv


def has_goals(tbl, r):
    return all(r[y.at] != "?" for y in tbl.cols.y)


def main(path, rows_wanted=None):
    src = list(csv(path))
    tbl = Tbl([src[0]])
    labelled = []
    flagged = []
    k = 5
    for i, row in enumerate(src[1:]):
        if len(labelled) >= 8:
            ds = sorted(labelled, key=lambda r: 0)  # placeholder to keep order
            dy = sorted(tbl.disty(r) for r in labelled)
            cut = dy[max(0, len(dy) // 4 - 1)] if len(dy) >= 4 else dy[0]
            near = sorted(((tbl.distx(row, r), j) for j, r in enumerate(labelled)))[:k]
            ws = [1.0 / (d + 1e-3) for d, _ in near]
            good = sum(w for w, (_, j) in zip(ws, near)
                       if tbl.disty(labelled[j]) <= cut)
            if good / sum(ws) >= 0.5:
                flagged.append(i)
        tbl.add(row)
        if has_goals(tbl, row):
            labelled.append(row)
    print("Flagged %d of %d arriving plans as likely top-quarter: %s"
          % (len(flagged), len(src) - 1, flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
