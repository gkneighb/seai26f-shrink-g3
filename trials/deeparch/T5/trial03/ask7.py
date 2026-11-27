import sys, json
from ezr import csv, Tbl, shuffle, srand, the


def load(path, subset=None):
    data = list(csv(path))
    header, body = data[0], data[1:]
    cols = Tbl([header]).cols
    ys = [c.at for c in cols.y]
    idx = list(range(len(body))) if subset is None else subset
    truth, rows, byx = {}, [], {}
    for i in idx:
        r = list(body[i])
        truth[i] = [r[a] for a in ys]
        m = list(r)
        for a in ys:
            m[a] = "?"
        rows.append(m)
        byx.setdefault(tuple(m[c.at] for c in cols.x), []).append(i)
    return header, rows, truth, byx, cols, idx


def main(path, subset=None):
    srand(the.seed)
    header, rows, truth, byx, cols, idx = load(path, subset)
    rowid = {}
    used = set()
    asked = []

    def model(x, ny):
        for i in byx[tuple(x)]:
            if i not in used:
                used.add(i)
                asked.append(i)
                return truth[i]
        i = byx[tuple(x)][0]
        return truth[i]

    t = Tbl([header] + [])
    for r in rows:
        t.add(r)
    t.model = model
    budget = 12
    lab = t.acquirer(min(budget, len(rows)))
    # map labelled rows to row numbers via the order in which they were asked
    pos = {id(r): k for k, r in enumerate(rows)}
    labelled_rows = [r for r in lab if r[cols.y[0].at] != "?"]
    # recover row numbers: match by x tuple and consumption order
    claim = {}
    out = []
    for r in labelled_rows:
        key = tuple(r[c.at] for c in cols.x)
        lst = [i for i in byx[key] if i in used]
        k = claim.get(key, 0)
        claim[key] = k + 1
        out.append(lst[min(k, len(lst) - 1)])
    picks = out
    print("Labelled %d runs; best first (row, bill):" % len(picks))
    for i in picks:
        print(i, truth[i])
    print("RESULT " + json.dumps({"labelled": sorted(used), "picks": picks}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: script.py file.csv [row numbers]")
    sub = [int(a) for a in sys.argv[2:]] or None
    main(sys.argv[1], sub)
