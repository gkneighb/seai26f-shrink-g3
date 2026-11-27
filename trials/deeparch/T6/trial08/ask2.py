import sys, json
from ezr import Tbl, csv


def predict(tbl, row, train, goal, k=5):
    near = sorted(train, key=lambda r: tbl.distx(row, r))[:k]
    ws = [1.0 / (tbl.distx(row, r) + 1e-3) for r in near]
    return sum(w * r[goal.at] for w, r in zip(ws, near)) / sum(ws)


def main(path, picks=None):
    tbl = Tbl(csv(path))
    ys = tbl.cols.y
    rows = tbl.rows
    targets = [i for i, r in enumerate(rows)
               if all(r[y.at] == "?" for y in ys)]
    for p in picks or []:
        try:
            p = int(p)
        except ValueError:
            continue
        if 0 <= p < len(rows) and p not in targets:
            targets.append(p)
    guesses = {}
    for i in targets:
        row = rows[i]
        g = {}
        for y in ys:
            train = [r for j, r in enumerate(rows)
                     if j != i and r[y.at] != "?"]
            g[y.name] = predict(tbl, row, train, y) if train else 0
        guesses[str(i)] = g
        print("row", i, "guessed", g)
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
