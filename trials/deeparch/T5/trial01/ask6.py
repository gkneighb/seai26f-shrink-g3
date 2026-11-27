import sys
from ezr import Tbl, csv


def load(path):
    return Tbl(csv(path))


def raw_rows(path):
    """Return header and raw string cells so values are quoted exactly as in the data."""
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                rows.append([s.strip() for s in l.split(",")])
    return rows[0], rows[1:]


def main(argv):
    path = argv[1]
    a_i, b_i = int(argv[2]), int(argv[3])
    tbl = load(path)
    header, raw = raw_rows(path)
    ra, rb = tbl.rows[a_i], tbl.rows[b_i]
    da, db = tbl.disty(ra), tbl.disty(rb)
    better = "a" if da <= db else "b"
    win, lose = (ra, rb) if better == "a" else (rb, ra)

    # Rank x columns by normalized difference between the two rows
    diffs = []
    for c in tbl.cols.x:
        d = c.dist(ra[c.at], rb[c.at])
        diffs.append((d, c))
    diffs.sort(key=lambda t: -t[0])

    goal = tbl.cols.y[0]
    print("Row a (%d): bill %s, distance-to-heaven %.3f" % (a_i, raw[a_i][goal.at], da))
    print("Row b (%d): bill %s, distance-to-heaven %.3f" % (b_i, raw[b_i][goal.at], db))
    print("Launch config %s: it has the lower training bill (%s vs %s)." % (
        better, raw[a_i if better == "a" else b_i][goal.at],
        raw[b_i if better == "a" else a_i][goal.at]))
    print("Settings that differ most between the two:")

    reasons = []
    for d, c in diffs:
        if d <= 0:
            continue
        if len(reasons) >= 3:
            break
        va, vb = raw[a_i][c.at], raw[b_i][c.at]
        if va == vb:
            continue
        print("  %s: a=%s b=%s (normalized gap %.2f)" % (c.name, va, vb, d))
        reasons.append({"column": c.name, "a": va, "b": vb})

    import json
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv)
