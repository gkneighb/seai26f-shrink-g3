import sys
from ezr import Tbl, csv, the


def raw_rows(file):
    out = []
    with open(file, encoding="utf-8-sig") as f:
        for line in f:
            l = line.split("%")[0].strip()
            if l != "":
                out.append([s.strip() for s in l.split(",")])
    return out


def main(file, a, b):
    t = Tbl(csv(file))
    raw = raw_rows(file)[1:]
    ra, rb = t.rows[a], t.rows[b]
    da, db = t.disty(ra), t.disty(rb)
    better = "a" if da <= db else "b"
    win, lose = (ra, rb) if better == "a" else (rb, ra)
    reasons = []
    for y in t.cols.y:
        nw, nl = y.norm(win[y.at]), y.norm(lose[y.at])
        gain = abs(nl - y.heaven) - abs(nw - y.heaven)
        if gain > 0:
            reasons.append((gain, y))
    reasons.sort(key=lambda p: -p[0])
    out = [{"column": y.name, "a": raw[a][y.at], "b": raw[b][y.at]}
           for _, y in reasons]

    name = {"a": "plan A", "b": "plan B"}
    print("Distance to ideal (0 = best) over all goals: plan A %.3f, plan B %.3f"
          % (da, db))
    if better == "a":
        print("The data supports backing plan A over plan B.")
    else:
        print("The data does not support backing plan A: %s scores better." % name[better])
    for _, y in reasons:
        wv, lv = win[y.at], lose[y.at]
        print("- %s: %s is lower (%s versus %s); lower is better."
              % (y.name, name[better], wv, lv))
    worse = [y.name for y in t.cols.y
             if y.norm(win[y.at]) > y.norm(lose[y.at])]
    if worse:
        print("Trade-off: %s is worse on %s." % (name[better], ", ".join(worse)))
    print("RESULT " + __import__("json").dumps({"better": better, "reasons": out}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
