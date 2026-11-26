import sys, json
from ezr import Tbl, csv, Num


def load(file):
    rows = list(csv(file))
    head, body = rows[0], rows[1:]
    head = list(head)
    for j, name in enumerate(head):
        name = str(name)
        if name[:1].isupper():
            if any(isinstance(r[j], str) and r[j] != "?" for r in body if j < len(r)):
                name = name[:1].lower() + name[1:]
        head[j] = name
    return head, body


def guess(file, wanted=None, k=5):
    head, body = load(file)
    tbl = Tbl([head] + body)
    ys = tbl.cols.y
    ycols = [y.at for y in ys]
    unl = lambda r: all(r[a] == "?" for a in ycols)
    if wanted is None:
        targets = [i for i, r in enumerate(tbl.rows) if unl(r)]
    else:
        targets = [i for i in wanted if 0 <= i < len(tbl.rows)]
    tset = set(targets)
    train = [r for i, r in enumerate(tbl.rows)
             if i not in tset and all(r[a] != "?" for a in ycols)]
    out = {}
    for i in targets:
        r = tbl.rows[i]
        near = sorted(((tbl.distx(r, t), n) for n, t in enumerate(train)))[:k]
        res = {}
        for y in ys:
            num = den = 0
            for d, n in near:
                w = 1 / (d + 1e-3)
                num += w * train[n][y.at]
                den += w
            res[y.name] = num / den if den else y.mid()
        out[str(i)] = res
        print("row", i, {a: round(b, 2) for a, b in res.items()})
    return out


def main():
    file = sys.argv[1]
    wanted = [int(x) for x in sys.argv[2:]] or None
    out = guess(file, wanted)
    print("RESULT " + json.dumps({"guesses": out}))


if __name__ == "__main__":
    main()
