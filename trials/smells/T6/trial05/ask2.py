import sys, json
from ezr import Tbl, csv, some, srand


def guess_all(t, k=7, cap=1500):
    ys = t.cols.y
    unl, lab = [], []
    for i, r in enumerate(t.rows):
        if all(r[y.at] == "?" for y in ys):
            unl.append(i)
        elif all(r[y.at] != "?" for y in ys):
            lab.append(r)
    srand(1)
    pool = some(lab, cap) if len(lab) > cap else lab
    out = {}
    for i in unl:
        r = t.rows[i]
        if not pool:
            out[str(i)] = {y.name: 0 for y in ys}
            continue
        near = sorted(((t.distx(r, p), j) for j, p in enumerate(pool)))[:k]
        w = [1.0 / (d + 0.05) for d, _ in near]
        g = {}
        for y in ys:
            s = sum(wi * float(pool[j][y.at]) for wi, (_, j) in zip(w, near))
            g[y.name] = round(s / sum(w), 4)
        out[str(i)] = g
    return out


def main(path):
    t = Tbl(csv(path))
    guesses = guess_all(t)
    print("Guessed probabilities (0..1) of long method (Is_LM+) and feature envy (Is_FE+):")
    for k, g in guesses.items():
        print("row", k, g)
    print("RESULT " + json.dumps({"guesses": guesses}))


if __name__ == "__main__":
    main(sys.argv[1])
