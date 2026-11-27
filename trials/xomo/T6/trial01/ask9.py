import sys
import json
from ezr import Tbl, csv


def residuals(tbl, k=5, cap=600):
    ys = tbl.cols.y
    rows = tbl.rows
    ok = [i for i, r in enumerate(rows)
          if all(isinstance(r[y.at], (int, float)) for y in ys)]
    step = max(1, len(ok) // cap)
    ref = ok[::step]
    nz = {i: [y.norm(rows[i][y.at]) for y in ys] for i in set(ok)}
    out = []
    for i in ok:
        r = rows[i]
        ds = sorted((tbl.distx(r, rows[j]), j) for j in ref if j != i)[:k]
        if not ds:
            continue
        ws = [1.0 / (d + 1e-3) for d, _ in ds]
        tot = sum(ws)
        err = 0.0
        for n, y in enumerate(ys):
            pred = sum(w * nz[j][n] for w, (_, j) in zip(ws, ds)) / tot
            err += (nz[i][n] - pred) ** 2
        out.append((err / len(ys), i))
    out.sort(key=lambda t: (-t[0], t[1]))
    return out


def main(path, picks=None):
    tbl = Tbl(csv(path))
    res = residuals(tbl)
    top = res[:5]
    names = [c.name for c in tbl.cols.y]
    print("Plans whose goals %s fit worst with similar plans:" % names)
    for e, i in top:
        print(i, round(e ** 0.5, 4), [tbl.rows[i][c.at] for c in tbl.cols.y])
    print("RESULT " + json.dumps({"strange": [i for _, i in top]}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
