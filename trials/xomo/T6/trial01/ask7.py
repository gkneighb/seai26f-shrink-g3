import sys
import json
from ezr import Tbl, csv, the


def main(path, picks=None):
    rows = list(csv(path))
    header, data = rows[0], rows[1:]
    probe = Tbl(iter([header]))
    ys = [c.at for c in probe.cols.y]
    xs = [c.at for c in probe.cols.x]

    # Hide the goals from the table; they are revealed only through the model.
    hidden = {}
    blank = []
    for i, r in enumerate(data):
        key = tuple(r[a] for a in xs)
        hidden.setdefault(key, []).append(i)
        b = list(r)
        for a in ys:
            b[a] = "?"
        blank.append(b)

    tbl = Tbl(iter([header] + blank))
    labelled = []

    def model(xvals, ny):
        idx = hidden[tuple(xvals)].pop(0)
        labelled.append(idx)
        return [data[idx][a] for a in ys]

    tbl.model = model
    cap = min(12, the.budget if False else 12)
    lab = tbl.acquirer(cap)
    pos = {id(r): i for i, r in enumerate(blank)}
    order = [pos[id(r)] for r in lab]   # best first
    # Map by identity: labelled rows are blank[i]; use the row's actual index
    picks_out = order[:12]
    seen = sorted(set(labelled))

    print("Review these %d plans (best first):" % len(picks_out), picks_out)
    print("Goals were looked at for %d plans." % len(labelled))
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks_out}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
