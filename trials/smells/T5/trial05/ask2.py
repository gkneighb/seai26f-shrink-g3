import sys, json
from ezr import csv, Tbl, Tree, Num


def load(path):
    return list(csv(path))


def is_unknown(row, ys):
    return all(row[y] == "?" for y in ys)


def main(path, picks=None):
    data = load(path)
    header, rows = data[0], data[1:]
    ys = [i for i, n in enumerate(header) if n.endswith(("+", "-"))]
    if picks:
        targets = [p for p in picks if 0 <= p < len(rows)]
    else:
        targets = [i for i, r in enumerate(rows) if is_unknown(r, ys)]
    tset = set(targets)
    train = [r for i, r in enumerate(rows)
             if i not in tset and all(r[y] != "?" for y in ys)]
    guesses = {}
    if not train:
        for t in targets:
            guesses[str(t)] = {header[y]: 0 for y in ys}
    else:
        tbl = Tbl([header] + train)
        trees = {}
        for y in ys:
            trees[y] = Tree(tbl, tbl.rows, Y=(lambda r, y=y: r[y]), acc=Num)
        for t in targets:
            g = {}
            for y in ys:
                g[header[y]] = round(float(trees[y].leaf(tbl, rows[t])), 4)
            guesses[str(t)] = g
    print("Guessed probability that each new method is a long method (Is_LM+) "
          "and/or has feature envy (Is_FE+):")
    for k, g in guesses.items():
        print("row", k, g)
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    picks = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else None
    main(sys.argv[1], picks)
