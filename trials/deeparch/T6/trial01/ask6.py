import sys, json
from ezr import Tbl, csv, Num, thing
from ask2 import guess


def raw_rows(path):
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out[1:]


def lit(tok):
    v = thing(tok)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return json.dumps(tok)
    try:
        json.loads(tok)
        return tok
    except Exception:
        return json.dumps(v)


def bill(t, i, train):
    y = t.cols.y[0]
    v = t.rows[i][y.at]
    if v != "?":
        return v
    return guess(t, t.rows[i], train)[y.name]


def binmean(t, c, labelled, v):
    y = t.cols.y[0].at
    if isinstance(c, Num) and isinstance(v, (int, float)):
        vals = sorted(r[c.at] for r in labelled
                      if isinstance(r[c.at], (int, float)))
        n = len(vals)
        if n == 0:
            return None
        def b(x):
            return min(4, int(5 * sum(1 for z in vals if z < x) / n))
        k = b(v)
        ys = [r[y] for r in labelled
              if isinstance(r[c.at], (int, float)) and b(r[c.at]) == k]
    else:
        ys = [r[y] for r in labelled if r[c.at] == v]
    return sum(ys) / len(ys) if ys else None


def main(path, extra):
    t = Tbl(csv(path))
    raw = raw_rows(path)
    a, b = int(extra[0]), int(extra[1])
    yat = t.cols.y[0].at
    ys = t.cols.y
    labelled = [r for r in t.rows if r[yat] != "?"]
    train = [r for i, r in enumerate(t.rows)
             if i not in (a, b) and all(r[y.at] != "?" for y in ys)]
    ba, bb = bill(t, a, train), bill(t, b, train)
    better = "a" if ba <= bb else "b"
    win, lose = (a, b) if better == "a" else (b, a)
    print("Row a (%d): %s = %s" % (a, t.cols.y[0].name, ba))
    print("Row b (%d): %s = %s" % (b, t.cols.y[0].name, bb))
    cands = []
    for c in t.cols.x:
        va, vb = t.rows[a][c.at], t.rows[b][c.at]
        if va == vb or va == "?" or vb == "?":
            continue
        mw = binmean(t, c, labelled, t.rows[win][c.at])
        ml = binmean(t, c, labelled, t.rows[lose][c.at])
        if mw is None or ml is None:
            continue
        cands.append((ml - mw, c))
    cands.sort(key=lambda p: -p[0])
    chosen = [p for p in cands if p[0] > 0][:3]
    if not chosen:
        chosen = cands[:1]
    parts = []
    print("Launch row %s: lower bill. Reasons:" % better)
    for gap, c in chosen:
        print("  %s: a=%s b=%s (similar runs in the winner's range average %.4g less)"
              % (c.name, raw[a][c.at], raw[b][c.at], gap))
        parts.append('{"column": %s, "a": %s, "b": %s}'
                     % (json.dumps(c.name), lit(raw[a][c.at]), lit(raw[b][c.at])))
    print('RESULT {"better": "%s", "reasons": [%s]}' % (better, ", ".join(parts)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
