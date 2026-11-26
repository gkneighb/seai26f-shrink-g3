import sys
from ezr import Tbl, Tree, csv, Num


def knn_predict(feats, lab, ycol, row, k=5):
    ds = []
    for r in lab:
        d = 0.0
        for at, lo, hi in feats:
            a, b = row[at], r[at]
            if a == "?" or b == "?":
                d += 0.25
                continue
            if isinstance(a, str) or isinstance(b, str):
                d += 0 if a == b else 1
                continue
            s = (hi - lo) or 1
            d += ((a - b) / s) ** 2
        ds.append((d, r[ycol]))
    ds.sort(key=lambda t: t[0])
    ds = ds[:k]
    ws = [1 / (d + 1e-6) for d, _ in ds]
    return sum(w * y for w, (_, y) in zip(ws, ds)) / sum(ws)


def solve(path, want=None):
    data = list(csv(path))
    tbl = Tbl(data)
    ys = tbl.cols.y
    rows = tbl.rows
    unk = [i for i, r in enumerate(rows)
           if all(r[y.at] == "?" for y in ys)]
    guesses = {}
    feats = []
    for c in tbl.cols.x:
        vals = [r[c.at] for r in rows
                if r[c.at] != "?" and not isinstance(r[c.at], str)]
        if vals:
            feats.append((c.at, min(vals), max(vals)))
    for y in ys:
        lab = [r for r in rows if r[y.at] != "?"]
        tree = None
        if len(lab) >= 6:
            try:
                tree = Tree(tbl, lab, Y=lambda r, a=y.at: r[a])
            except Exception:
                tree = None
        for i in unk:
            row = rows[i]
            if not lab:
                g = 0.0
            else:
                g = knn_predict(feats, lab, y.at, row)
                if tree is not None:
                    try:
                        g = 0.5 * g + 0.5 * tree.leaf(tbl, row)
                    except Exception:
                        pass
            guesses.setdefault(str(i), {})[y.name] = g
    return guesses


def main():
    import json
    path = sys.argv[1]
    g = solve(path)
    for k, v in g.items():
        print("row", k, "predicted", v)
    print("RESULT " + json.dumps({"guesses": g}))


if __name__ == "__main__":
    main()
