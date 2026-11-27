import sys, json
import ezr
from ezr import Tbl, Num, csv, keysort, some, srand

K = 7
MAXTRAIN = 1500


def clean(cell, col):
    if cell == "?":
        return cell
    if isinstance(col, Num):
        if isinstance(cell, bool):
            return 1 if cell else 0
        if isinstance(cell, str):
            s = cell.strip().lower()
            if s == "true":
                return 1
            if s == "false":
                return 0
            try:
                return float(s)
            except ValueError:
                return "?"
    return cell


def load(path):
    rows = list(csv(path))
    header, body = rows[0], rows[1:]
    tbl = Tbl([header])
    cols = tbl.cols.all
    out = []
    for r in body:
        r = list(r) + ["?"] * (len(cols) - len(r))
        out.append([clean(r[c.at], c) for c in cols])
    return header, out


def predict(tbl, train, row, ys):
    scored = keysort([(tbl.distx(row, r), r) for r in train], lambda p: p[0])[:K]
    res = {}
    for y in ys:
        num = den = 0.0
        for d, r in scored:
            w = 1.0 / (d + 0.05)
            num += w * float(r[y.at])
            den += w
        res[y.name] = round(num / den, 4) if den else 0.0
    return res


def main(path, picks):
    srand(1)
    header, body = load(path)
    tbl = Tbl([header])
    ys = tbl.cols.y
    unl = [i for i, r in enumerate(body) if all(r[y.at] == "?" for y in ys)]
    targets = sorted(set(unl) | set(p for p in picks if 0 <= p < len(body)))
    tset = set(targets)
    for r in body:
        tbl.add(r)
    train = [r for i, r in enumerate(body)
             if i not in tset and all(r[y.at] != "?" for y in ys)]
    train = some(train, MAXTRAIN) if len(train) > MAXTRAIN else train
    guesses = {}
    for i in targets:
        if train:
            g = predict(tbl, train, body[i], ys)
        else:
            g = {y.name: 0.0 for y in ys}
        guesses[str(i)] = g
        print("row %d: %s" % (i, "  ".join("%s=%.2f" % (k, v) for k, v in g.items())))
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: script.py <csv> [row numbers]")
        sys.exit(1)
    picks = []
    for a in sys.argv[2:]:
        try:
            picks.append(int(a))
        except ValueError:
            pass
    main(sys.argv[1], picks)
