import sys, json
from ezr import Tbl, csv, Num, least


def raw_rows(file):
    out = []
    with open(file, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out


def importance(tbl):
    Y = tbl.Y()
    scores = {}
    for c in tbl.cols.x:
        best = least()
        tbl.cuts(tbl.rows, c, Y, Num, best)
        b = best()
        scores[c.at] = b[0] if b else float("inf")
    return scores


def fmt(tok):
    try:
        float(tok)
        return tok
    except ValueError:
        return json.dumps(tok)


def main(argv):
    file = argv[1]
    a, b = int(argv[2]), int(argv[3])
    tbl = Tbl(csv(file))
    raw = raw_rows(file)[1:]
    names = tbl.cols.names
    ra, rb = tbl.rows[a], tbl.rows[b]
    da, db = tbl.disty(ra), tbl.disty(rb)
    gat = tbl.cols.y[0].at
    better = "a" if da <= db else "b"
    scores = importance(tbl)
    diff = [c for c in tbl.cols.x if raw[a][c.at] != raw[b][c.at]]
    diff.sort(key=lambda c: scores[c.at])
    top = diff[:4]
    print("Row a (%d): %s = %s" % (a, names[gat], raw[a][gat]))
    print("Row b (%d): %s = %s" % (b, names[gat], raw[b][gat]))
    print("Launch config %s: its bill is lower (distance to best %.3f vs %.3f)."
          % (better, min(da, db), max(da, db)))
    print("Settings that differ and matter most for the bill:")
    for c in top:
        print("  %s: a=%s b=%s" % (c.name, raw[a][c.at], raw[b][c.at]))
    items = []
    for c in top:
        items.append('{"column": %s, "a": %s, "b": %s}' % (
            json.dumps(c.name), fmt(raw[a][c.at]), fmt(raw[b][c.at])))
    items.append('{"column": %s, "a": %s, "b": %s}' % (
        json.dumps(names[gat]), fmt(raw[a][gat]), fmt(raw[b][gat])))
    print('RESULT {"better": "%s", "reasons": [%s]}' % (better, ", ".join(items)))


if __name__ == "__main__":
    main(sys.argv)
