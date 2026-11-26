import sys, json
from ezr import Tbl, csv


def known(t, row):
    return all(isinstance(row[c.at], (int, float)) for c in t.cols.y)


def main(path, args):
    t = Tbl(csv(path))
    rows = t.rows
    idx = [i for i, r in enumerate(rows) if known(t, r)]
    k = 5
    scored = []
    for i in idx:
        ds = sorted((t.distx(rows[i], rows[j]), j) for j in idx if j != i)[:k]
        if not ds:
            continue
        ws = [1.0 / (d + 1e-3) for d, _ in ds]
        tot = 0.0
        for c in t.cols.y:
            p = sum(w * rows[j][c.at] for w, (_, j) in zip(ws, ds)) / sum(ws)
            tot += (c.norm(rows[i][c.at]) - c.norm(p)) ** 2
        scored.append(((tot / len(t.cols.y)) ** 0.5, i))
    scored.sort(key=lambda z: (-z[0], z[1]))
    top = scored[:5]
    print("Plans whose goals least fit what similar plans show (misfit, higher is stranger):")
    for s, i in top:
        print(i, round(s, 4), [rows[i][c.at] for c in t.cols.y])
    print("RESULT " + json.dumps({"strange": [i for _, i in top]}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
