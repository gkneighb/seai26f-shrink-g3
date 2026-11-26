import sys, json
from ezr import Tbl, csv


def unlabelled(tbl, row):
    return all(row[c.at] == "?" for c in tbl.cols.y)


def predict(tbl, known, row, k=5):
    near = sorted(known, key=lambda r: tbl.distx(row, r))[:k]
    out = {}
    for y in tbl.cols.y:
        ws = [(1.0 / (tbl.distx(row, r) + 1e-3), r[y.at]) for r in near]
        tot = sum(w for w, _ in ws)
        out[y.name] = sum(w * v for w, v in ws) / tot if tot else y.mid()
    return out


def main(path, picks):
    tbl = Tbl(csv(path))
    known = [r for r in tbl.rows
             if not unlabelled(tbl, r)
             and all(isinstance(r[c.at], (int, float)) for c in tbl.cols.y)]
    guesses = {}
    for i, r in enumerate(tbl.rows):
        if unlabelled(tbl, r):
            if known:
                guesses[str(i)] = predict(tbl, known, r)
            else:
                guesses[str(i)] = {y.name: y.mid() for y in tbl.cols.y}
    print("Estimated bills (nearest past configs, weighted average):")
    for i, g in guesses.items():
        for name, v in g.items():
            print("row %s: %s ~ %.4g" % (i, name, v))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
