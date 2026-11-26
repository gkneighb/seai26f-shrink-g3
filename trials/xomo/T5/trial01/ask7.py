import sys, json
from ezr import csv, Tbl, Cols, the, srand, keysort


def load(path, only=None):
    src = list(csv(path))
    header, data = src[0], src[1:]
    cols = Cols(header)
    ys = [c.at for c in cols.y]
    xs = [c.at for c in cols.x]
    idx = list(range(len(data))) if not only else [i for i in only if 0 <= i < len(data)]
    truth, rows, where = {}, [], {}
    for i in idx:
        r = list(data[i])
        key = tuple(r[a] for a in xs)
        truth.setdefault(key, []).append([r[a] for a in ys])
        for a in ys:
            r[a] = "?"
        rows.append(r)
        where[id(r)] = i
    return header, rows, where, truth


def main(path, only=None):
    header, rows, where, truth = load(path, only)
    used = {}

    def model(x, ny):
        key = tuple(x)
        lst = truth[key]
        k = used.get(key, 0)
        used[key] = k + 1
        return lst[min(k, len(lst) - 1)]

    srand(the.seed)
    t = Tbl([header] + rows)
    t.model = model
    n = min(12, len(rows))
    lab = t.acquirer(n)
    ycol = t.cols.y[0].at
    lab = [r for r in lab if r[ycol] != "?"][:12]
    lab = keysort(lab, t.Y())
    picks = [where[id(r)] for r in lab]
    labelled = list(picks)
    if lab and len(picks) < 12:
        best = lab[0]
        rest = [r for r in rows if r[ycol] == "?"]
        rest = keysort(rest, lambda r: t.distx(r, best))
        for r in rest[:12 - len(picks)]:
            picks.append(where[id(r)])
    print("Send these plans (row numbers, best first) for full cost review:")
    print(picks)
    print("RESULT " + json.dumps({"labelled": labelled, "picks": picks}))


if __name__ == "__main__":
    only = [int(a) for a in sys.argv[2:]] or None
    main(sys.argv[1], only)
