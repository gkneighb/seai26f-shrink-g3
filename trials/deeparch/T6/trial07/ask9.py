import sys, json
from ezr import Tbl, csv


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def main(path, picks):
    tbl = Tbl(csv(path))
    ycol = tbl.cols.y[0]
    xs = [c.at for c in tbl.cols.x]
    rows = tbl.rows
    lo, hi = {}, {}
    for c in xs:
        v = [r[c] for r in rows if is_num(r[c])]
        if v:
            lo[c], hi[c] = min(v), max(v)

    def gap(c, a, b):
        if is_num(a) and is_num(b):
            r = hi[c] - lo[c]
            return abs(a - b) / r if r > 0 else 0.0
        return 0.0 if a == b else 1.0

    def dist(a, b):
        return sum(gap(c, a[c], b[c]) ** 2 for c in xs) ** 0.5

    lab = [i for i, r in enumerate(rows) if is_num(r[ycol.at])]
    k = 5
    scored = []
    for i in lab:
        ds = sorted((dist(rows[i], rows[j]), j) for j in lab if j != i)[:k]
        if not ds:
            continue
        ws = [(1.0 / (d + 1e-3), rows[j][ycol.at]) for d, j in ds]
        tot = sum(w for w, _ in ws)
        pred = sum(w * y for w, y in ws) / tot
        scored.append((abs(rows[i][ycol.at] - pred), i, pred))
    scored.sort(key=lambda t: -t[0])
    top = scored[:5]
    print("Runs whose bill is least explained by their settings "
          "(compared with the bill of the most similar other runs):")
    for s, i, p in top:
        print("row %d: bill=%s, expected ~ %.4g, gap %.4g"
              % (i, rows[i][ycol.at], p, s))
    print("RESULT " + json.dumps({"strange": [i for _, i, _ in top]}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
