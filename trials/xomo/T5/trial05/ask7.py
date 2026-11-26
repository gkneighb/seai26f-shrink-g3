import sys
from ezr import csv, Tbl, srand, the


def main(path):
    data = list(csv(path))
    header, body = data[0], data[1:]
    probe = Tbl([header])
    ys = [c.at for c in probe.cols.y]
    xs = [c.at for c in probe.cols.x]

    truth = {}
    masked = []
    for r in body:
        key = tuple(r[a] for a in xs)
        truth.setdefault(key, [r[a] for a in ys])
        m = list(r)
        for a in ys:
            m[a] = "?"
        masked.append(m)

    def model(xvals, ny):
        return truth[tuple(xvals)]

    tbl = Tbl([header] + masked)
    tbl.model = model
    srand(the.seed)
    idx = {id(r): i for i, r in enumerate(tbl.rows)}
    lab = tbl.acquirer(12)
    lab = lab[:12]
    picks = [idx[id(r)] for r in lab]

    print("Send these %d plans for full cost review (best first):" % len(picks))
    for p in picks:
        print("  row", p)
    import json
    print("RESULT " + json.dumps({"labelled": picks, "picks": picks}))


if __name__ == "__main__":
    main(sys.argv[1])
