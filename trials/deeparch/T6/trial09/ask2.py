import sys, json
from ezr import Tbl, Tree, csv, Num


def guess(path, picks=None):
    t = Tbl(csv(path))
    ycols = t.cols.y
    y = ycols[0].at
    want = set()
    for p in picks or []:
        try:
            want.add(int(p))
        except ValueError:
            pass
    if not want:
        want = {i for i, r in enumerate(t.rows)
                if all(r[c.at] == "?" for c in ycols)}
    train = [r for i, r in enumerate(t.rows)
             if i not in want and r[y] != "?"]
    out = {}
    if not train:
        return {str(i): {ycols[0].name: 0} for i in sorted(want)}
    mean = sum(r[y] for r in train) / len(train)
    tree = Tree(t, train, Y=lambda r: r[y], acc=Num)
    for i in sorted(want):
        try:
            g = tree.leaf(t, t.rows[i])
        except Exception:
            g = mean
        if g is None or g != g:
            g = mean
        out[str(i)] = {ycols[0].name: g}
    return out


def main(path, picks=None):
    g = guess(path, picks)
    print("Guessed training bill for each unlabelled config:")
    for k, v in g.items():
        print("row", k, v)
    print("RESULT " + json.dumps({"guesses": g}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
