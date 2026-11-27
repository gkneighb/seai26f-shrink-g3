import sys, json
from ezr import Tbl, csv


def isnum(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def run(path, k=5, warm=8, frac=0.25):
    src = list(csv(path))
    names, rows = src[0], src[1:]
    tbl = Tbl([names])
    ys = [c.at for c in tbl.cols.y]
    known = []
    flagged = []
    for i, r in enumerate(rows):
        if len(known) >= warm:
            ds = [tbl.disty(z) for z in known]
            cut = sorted(ds)[max(0, int(len(ds) * frac) - 1)]
            near = sorted(range(len(known)),
                          key=lambda j: tbl.distx(r, known[j]))[:k]
            ws = [1.0 / (tbl.distx(r, known[j]) + 1e-3) for j in near]
            est = sum(w * ds[j] for w, j in zip(ws, near)) / sum(ws)
            if est <= cut:
                flagged.append(i)
        tbl.add(r)
        if all(isnum(r[a]) for a in ys):
            known.append(r)
    return flagged, len(rows)


def main(path, picks=None):
    flagged, n = run(path)
    print("Rows arriving: %d" % n)
    print("Rows flagged as likely among the best quarter (decided on arrival, "
          "from earlier rows only): %d" % len(flagged))
    print("Flagged rows: %s" % flagged)
    print("RESULT " + json.dumps({"flagged": flagged}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
