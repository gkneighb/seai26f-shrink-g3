import sys, json
from ezr import Tbl, Tree, csv


def build(header, rows):
    tbl = Tbl([header] + rows)
    ok = [r for r in rows
          if all(isinstance(r[y.at], (int, float)) for y in tbl.cols.y)]
    if len(ok) < 12:
        return None
    tr = Tree(tbl, ok)
    preds = sorted(tr.leaf(tbl, r) for r in ok)
    thr = preds[max(0, int(len(preds) * 0.25) - 1)]
    return tbl, tr, thr


def run(path):
    src = list(csv(path))
    header, rows = src[0], src[1:]
    flagged = []
    model, last = None, 0
    for i, r in enumerate(rows):
        if i >= 16 and (model is None or i >= last * 1.15 + 1):
            m = build(header, rows[:i])
            if m is not None:
                model, last = m, i
        if model is not None:
            tbl, tr, thr = model
            if tr.leaf(tbl, r) <= thr:
                flagged.append(i)
    return flagged, len(rows)


def main(argv):
    flagged, n = run(argv[1])
    print("Flagged %d of %d arriving methods as likely worst offenders "
          "(predicted in the smelliest quarter, using only earlier rows):" % (len(flagged), n))
    print(", ".join(str(i) for i in flagged))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main(sys.argv)
