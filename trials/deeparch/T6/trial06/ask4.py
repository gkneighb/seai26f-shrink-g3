import sys, json
from ezr import Tbl, Tree, csv


def run(path):
    src = csv(path)
    names = next(src)
    rows = list(src)
    t = Tbl([names])
    at = t.cols.y[0].at
    seen = []
    flagged = []
    tree = None
    last = 0
    thr = None
    for k, r in enumerate(rows):
        n = len(seen)
        if n >= 10:
            if tree is None or n - last >= max(5, n // 10):
                tree = Tree(t, seen, Y=lambda z: z[at])
                ys = sorted(z[at] for z in seen)
                thr = ys[len(ys) // 4]
                last = n
            pred = tree.leaf(t, r)
            if pred <= thr:
                flagged.append(k)
        if r[at] != "?":
            seen.append(r)
    return flagged, len(rows)


def main(path, picks=None):
    flagged, n = run(path)
    print("Flagged %d of %d arriving configs as likely cheap "
          "(predicted bill in the best quarter so far)." % (len(flagged), n))
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
