import sys
from ezr import Tbl, Num, thing, the


def read_raw(path):
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out


def build(raw):
    names = list(raw[0])
    body = raw[1:]
    rows = [[thing(s) for s in r] for r in body]
    tnames = list(names)
    for j, n in enumerate(names):
        if n[:1].isupper():
            bad = any(not isinstance(r[j], (int, float)) and r[j] != "?"
                      for r in rows)
            if bad:
                tnames[j] = n.lower()  # treat as symbolic so it can't crash
    tbl = Tbl([tnames] + rows)
    return names, body, tbl


def main(argv):
    raw = read_raw(argv[1])
    a, b = int(argv[2]), int(argv[3])
    names, body, tbl = build(raw)
    ra, rb = tbl.rows[a], tbl.rows[b]
    da, db = tbl.disty(ra), tbl.disty(rb)
    better = "a" if da <= db else "b"
    win, lose = (ra, rb) if better == "a" else (rb, ra)
    wi, li = (a, b) if better == "a" else (b, a)
    reasons = []
    print("Distance to heaven (0 = best): row %d (a) = %.3f, row %d (b) = %.3f"
          % (a, da, b, db))
    if better == "b":
        print("Note: the data favours plan B, not plan A.")
    print("Plan %s (row %d) is better than plan %s (row %d)."
          % (better.upper(), wi, "B" if better == "a" else "A", li))
    print("\nGoals (lower is better):")
    for y in tbl.cols.y:
        va, vb = ra[y.at], rb[y.at]
        w, l = win[y.at], lose[y.at]
        if w < l:
            print("  %s: plan %s has %s versus %s -- better"
                  % (names[y.at], better.upper(), body[wi][y.at], body[li][y.at]))
            reasons.append({"column": names[y.at], "a": body[a][y.at],
                            "b": body[b][y.at]})
        elif w > l:
            print("  %s: plan %s has %s versus %s -- worse (trade-off)"
                  % (names[y.at], better.upper(), body[wi][y.at], body[li][y.at]))
        else:
            print("  %s: tied at %s" % (names[y.at], body[a][y.at]))
    diffs = []
    for c in tbl.cols.x:
        if ra[c.at] != rb[c.at]:
            diffs.append((c.dist(ra[c.at], rb[c.at]), c))
    diffs.sort(key=lambda t: -t[0])
    print("\nLargest differences in project inputs:")
    for d, c in diffs[:5]:
        print("  %s: a=%s b=%s" % (names[c.at], body[a][c.at], body[b][c.at]))
        reasons.append({"column": names[c.at], "a": body[a][c.at],
                        "b": body[b][c.at]})
    import json
    print("RESULT " + json.dumps({"better": better, "reasons": reasons}))


if __name__ == "__main__":
    main(sys.argv)
