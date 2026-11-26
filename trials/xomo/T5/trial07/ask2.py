import sys, json
from ezr import csv, Tbl, Num, rounded


def load(file):
    rows = list(csv(file))
    header, data = rows[0], rows[1:]
    header = [str(h) for h in header]
    for r in data:
        for j, h in enumerate(header):
            if j < len(r) and h[:1].isupper() and isinstance(r[j], str) and r[j] != "?":
                r[j] = "?"
    return header, data


def is_unlabelled(tbl, row):
    return all(row[y.at] == "?" for y in tbl.cols.y)


def guess(tbl, row, labelled, k=5):
    ys = tbl.cols.y
    if not labelled:
        return {y.name: y.mid() for y in ys}
    near = sorted(labelled, key=lambda r: tbl.distx(row, r))[:k]
    out = {}
    for y in ys:
        num = den = 0.0
        for r in near:
            v = r[y.at]
            if v == "?":
                continue
            w = 1.0 / (tbl.distx(row, r) + 0.05)
            num += w * v
            den += w
        out[y.name] = num / den if den else y.mid()
    return out


def main(file, wanted=None):
    header, data = load(file)
    tbl = Tbl([header] + data)
    labelled = [r for r in tbl.rows if not is_unlabelled(tbl, r)]
    guesses = {}
    for i, r in enumerate(tbl.rows):
        if is_unlabelled(tbl, r):
            if wanted is not None and i not in wanted:
                continue
            g = guess(tbl, r, labelled)
            guesses[str(i)] = {k: float(rounded(v, 3)) for k, v in g.items()}
    print("Guesses for %d uncosted plans (from %d costed rows):" % (len(guesses), len(labelled)))
    for k, g in guesses.items():
        print(" row", k, g)
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    wanted = None
    if len(sys.argv) > 2:
        wanted = {int(a) for a in sys.argv[2:]}
    main(sys.argv[1], wanted)
