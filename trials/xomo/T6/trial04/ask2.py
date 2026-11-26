import sys, json
from ezr import Tbl, csv, show

K = 5


def is_unlabelled(t, r):
    return all(r[y.at] == "?" for y in t.cols.y)


def is_labelled(t, r):
    return all(r[y.at] != "?" for y in t.cols.y)


def guess(t, labelled, idx, k=K):
    row = t.rows[idx]
    near = []
    for j in labelled:
        if j == idx:
            continue
        near.append((t.distx(row, t.rows[j]), j))
    near.sort()
    near = near[:k]
    out = {}
    for y in t.cols.y:
        vals = [(d, t.rows[j][y.at]) for d, j in near
                if t.rows[j][y.at] != "?"]
        if not vals:
            out[y.name] = 0
            continue
        ws = [1.0 / (d + 1e-6) for d, _ in vals]
        tot = sum(ws)
        out[y.name] = round(sum(w * v for w, (_, v) in zip(ws, vals)) / tot, 4)
    return out


def main(path, picks=None):
    t = Tbl(csv(path))
    labelled = [i for i, r in enumerate(t.rows) if is_labelled(t, r)]
    targets = [i for i, r in enumerate(t.rows) if is_unlabelled(t, r)]
    for p in picks or []:
        if 0 <= p < len(t.rows) and p not in targets:
            targets.append(p)
    guesses = {}
    names = [y.name for y in t.cols.y]
    print("Guesses (mean of %d nearest costed plans, by distance over "
          "independent columns) for %s" % (K, ", ".join(names)))
    for i in targets:
        g = guess(t, labelled, i)
        guesses[str(i)] = g
        print("row %d  %s" % (i, " ".join("%s=%s" % (k, show(v))
                                          for k, v in g.items())))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    args = sys.argv[1:]
    picks = [int(a) for a in args[1:]] if len(args) > 1 else None
    main(args[0], picks)
